"""bridge4.py - public VLA weights trained on BridgeData V2, open-loop replay on their own data, first-pass check (S-infer).

    python p4/bridge4.py --model spatialvla      # spatialvla ecot
Data: the first episodes of IPEC-COMMUNITY/bridge_orig_lerobot (third-person camera, 5 Hz). Every selected frame and the instruction go to the model, its
first predicted action is compared with the recorded one. Metric: mean absolute error of the 7 action values divided by their standard deviation over the
replayed episodes, lower is better; reference = the mean action of these episodes. The episodes may have been in the training data of the models: this
checks loading and input handling, not generalisation, and it is not a success rate. Pass: below the reference and equal repeated outputs.
"""
import argparse
import json

import numpy as np
import torch

from p4common import clean_hf, finish, gpu_note, guarded, make_run

DATA_ID = "IPEC-COMMUNITY/bridge_orig_lerobot"
MODELS = {"spatialvla": ("IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge", 200, "SpatialVLA 4B (Qu et al. 2025), Bridge fine-tune, action grid tokens and 3D position "
                         "encoding from an estimated depth map"),
          "ecot": ("Embodied-CoT/ecot-openvla-7b-bridge", 60, "ECoT (Zawalski et al. 2024) on OpenVLA 7B: written plan, sub-task, move and object positions before "
                   "the action tokens")}


def episodes(n):
    """[(images, actions [T 7], instruction)] of the first n episodes with an instruction"""
    import av
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    get = lambda f: hf_hub_download(DATA_ID, f, repo_type="dataset")                                             # noqa: E731
    task = {}
    for ln in open(get("meta/tasks.jsonl")):
        r = json.loads(ln)
        task[r["task_index"]] = r["task"]
    out, i = [], 0
    while len(out) < n and i < 60:
        t = pq.read_table(get(f"data/chunk-000/episode_{i:06d}.parquet"), columns=["action", "task_index"]).to_pydict()
        s, a = task.get(t["task_index"][0], ""), np.array(t["action"], np.float32)
        if s.strip() and len(a) >= 10:
            with av.open(get(f"videos/chunk-000/observation.images.image_0/episode_{i:06d}.mp4")) as c:
                im = [f.to_image() for f in c.decode(video=0)]
            if len(im) == len(a):
                out.append((im, a, s.strip()))
        i += 1
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} usable episodes")
    return out


def build(name, mid):
    import transformers as T
    dt = torch.bfloat16
    if name == "spatialvla":
        proc = T.AutoProcessor.from_pretrained(mid, trust_remote_code=True)
        m = T.AutoModel.from_pretrained(mid, trust_remote_code=True, torch_dtype=dt).eval().cuda()

        def act(im, s):
            x = proc(images=[im], text=f"What action should the robot take to {s.lower().rstrip('.')}?", return_tensors="pt")
            o = proc.decode_actions(m.predict_action(x), unnorm_key="bridge_orig/1.0.0")
            a = o["actions"] if isinstance(o, dict) else o
            return np.asarray(a, np.float32).reshape(-1, 7)[0], ""
        return act
    proc = T.AutoProcessor.from_pretrained(mid, trust_remote_code=True)
    m = T.AutoModelForVision2Seq.from_pretrained(mid, trust_remote_code=True, torch_dtype=dt, low_cpu_mem_usage=True).eval().cuda()
    st = m.norm_stats["bridge_orig"]["action"]
    lo, hi, mask = np.array(st["q01"]), np.array(st["q99"]), np.array(st.get("mask", [True] * 7))
    V1 = ("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. "
          "USER: What action should the robot take to {s}? ASSISTANT: TASK:")

    def act(im, s):
        x = proc(V1.format(s=s.lower()), im).to("cuda", dtype=dt)
        o = m.generate(**x, max_new_tokens=1024, do_sample=False)[0, x["input_ids"].shape[1]:]
        o = o[o != proc.tokenizer.eos_token_id]
        if len(o) < 7:
            raise RuntimeError("fewer than 7 tokens generated")
        k = np.clip(m.vocab_size - o[-7:].cpu().numpy() - 1, 0, len(m.bin_centers) - 1)
        a = m.bin_centers[k]
        return np.where(mask, 0.5 * (a + 1) * (hi - lo + 1e-8) + lo, a).astype(np.float32), proc.tokenizer.decode(o[:-7], skip_special_tokens=True)
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    mid, nf, note = MODELS[a.model]
    run = make_run(f"vla4_{a.model}", "P4_VLA", "S-infer", a.max_min)

    def go():
        E = episodes(a.episodes)
        A = np.concatenate([e[1] for e in E])
        mu, sd = A.mean(0), A.std(0)
        sd = np.where(sd < 1e-4, 1.0, sd)
        fr = [(k, t) for k, e in enumerate(E) for t in range(len(e[1]))]
        fr = [fr[i] for i in np.unique(np.linspace(0, len(fr) - 1, nf).astype(int))]
        try:
            act = build(a.model, mid)
            P, R, text = [], [], ""
            with torch.no_grad():
                for n, (k, t) in enumerate(fr):
                    p, s = act(E[k][0][t], E[k][2])
                    P.append(p)
                    R.append(E[k][1][t])
                    text = text or s
                    run.log(n, err=float((np.abs(P[-1] - R[-1]) / sd).mean()))
                    if run.out_of_time():
                        break
                same = all(np.array_equal(act(E[k][0][t], E[k][2])[0], P[n]) for n, (k, t) in enumerate(fr[:3]))
        finally:
            clean_hf(mid)
        P, R = np.stack(P), np.stack(R)
        e = np.abs(P - R) / sd
        val, ref = float(e.mean()), float((np.abs(R - mu) / sd).mean())
        cor = [round(float(np.corrcoef(P[:, i], R[:, i])[0, 1]), 2) if P[:, i].std() > 1e-6 and R[:, i].std() > 1e-6 else None for i in range(7)]
        np.savez(run.dir / "actions.npz", pred=P, true=R)
        (run.dir / "reasoning.txt").write_text(text)
        ok = same and val < ref
        return finish(run, "pass" if ok else "fail", "below the mean action, repeated outputs equal" if ok else
                      ("repeated outputs differ" if not same else "not below the mean action"), "normalised action error, open loop (lower is better)",
                      round(val, 4), round(ref, 4), f"{note}; weights {mid}; {len(P)} frames of {len(E)} Bridge episodes; error per dimension "
                      f"{[round(float(v), 2) for v in e.mean(0)]}, correlation {cor}{gpu_note()}")
    guarded(run, note, go)


if __name__ == "__main__":
    main()
