import os
import time
import base64
import numpy as np
from typing import List, Tuple

from openai import OpenAI
from scipy.io import savemat 


N = 526
IMG_DIR = "./PersonIdo"  

MODEL_NAME = "o1" # MODEL_NAME = "gpt-4o"
# MODEL_NAME = "deepseek-v3-2-exp"
# MODEL_NAME = "claude-sonnet-4-5-20250929"
# MODEL_NAME = "gemini-2.0-flash-exp"
# MODEL_NAME = "grok-4"
# MODEL_NAME = "qwen3-235b-a22b"




client = OpenAI(
    api_key="input your key",
    base_url="https://api.chatanywhere.tech/v1"
)


def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def ask_same_motion(img_path_a: str, img_path_b: str, retry: int = 1) -> bool:
    def _query(strict: bool = False) -> str:
        img_a = encode_image(img_path_a)
        img_b = encode_image(img_path_b)
        user_text = "Do these two neighboring frames depict the same human motion? Answer with a single word: Yes or No."
        if strict:
            user_text = (
                "Answer strictly with a single token: YES or NO. "
                "Do these two neighboring frames depict the same human motion?"
            )
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_a}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b}"}}
                    ]
                }
            ]
        )
        return (completion.choices[0].message.content or "").strip()

    ans = _query(strict=False)
    norm = ans.lower()
    if norm in ("yes", "no"):
        return norm == "yes"
    if retry > 0:
        ans = _query(strict=True)
        norm = ans.lower()
        if norm in ("yes", "no"):
            return norm == "yes"

    print(f"[Warn] Ambiguous LLM answer '{ans}'. Defaulting to 'No' (different).")
    return False

def compute_bounds_from_adjacent(equal_adjacent: List[bool]) -> Tuple[List[int], List[int]]:
    l = [0] * N
    r = [0] * N
    # i: 0-based
    for i in range(N):
        li = i
        while li - 1 >= 0 and equal_adjacent[li - 1]:
            li -= 1
        ri = i
        while ri + 1 <= N - 1 and equal_adjacent[ri]:
            ri += 1
        l[i] = li + 1
        r[i] = ri + 1
    return l, r

def build_G_from_bounds(l: List[int], r: List[int]) -> np.ndarray:
    G = np.zeros((N, N), dtype=int)
    for i in range(1, N + 1):
        neighbors = [j for j in range(l[i - 1], r[i - 1] + 1) if j != i]
        G[i - 1, i - 1] = -len(neighbors)
        for j in neighbors:
            G[i - 1, j - 1] = 1
    return G


def main():
    t0 = time.perf_counter()  # 计时起点

    img_paths = [os.path.join(IMG_DIR, f"{k}.png") for k in range(1, N + 1)]
    for p in img_paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Image not found: {p}")
    print(f"[Info] Loaded {N} frames from '{IMG_DIR}': {[os.path.basename(p) for p in img_paths]}")

    equal_adjacent = []
    for k in range(N - 1):
        a, b = img_paths[k], img_paths[k + 1]
        same = ask_same_motion(a, b)
        equal_adjacent.append(same)
        print(f"[LLM] ({k+1}, {k+2}) same motion? -> {same}")

    l, r = compute_bounds_from_adjacent(equal_adjacent)
    for i in range(N):
        print(f"[Bounds] i={i+1}: l_i={l[i]}, r_i={r[i]}")

    G = build_G_from_bounds(l, r)
    print("\n[Result] TVS matrix G:")
    print(G)

    np.save("G.npy", G)
    np.savetxt("G.csv", G, fmt="%d", delimiter=",")

    li = np.asarray(l, dtype=np.int32)
    ri = np.asarray(r, dtype=np.int32)
    adj = np.asarray(equal_adjacent, dtype=np.int8)  # 长度 N-1

    savemat("G.mat", {
        "G": G,
        "li": li,
        "ri": ri,
        "equal_adjacent": adj
    })
    print("[Save] Wrote G.mat (vars: G, li, ri, equal_adjacent)")

    for i in range(1, N + 1):
        neighbors = [j for j in range(l[i - 1], r[i - 1] + 1) if j != i]
        print(f"[Neighbors] i={i}: N_i = {neighbors}  (|N_i|={len(neighbors)})")

    t1 = time.perf_counter()
    print(f"\n[Timing] Total runtime: {t1 - t0:.3f} seconds")

if __name__ == "__main__":
    main()
