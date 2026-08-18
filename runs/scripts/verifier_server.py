"""医学验证器的 HTTP 服务：整台机器只装一份 3B 模型，供所有训练/评测进程共用。

【为什么要单独拆出来】
GRPO 的奖励函数在每个训练 rank 上都会执行。原来在进程内 from_pretrained 的写法，
4 卡训练就是 4 份 6GB 模型；而 24GB 的卡装完 16.4GB 的策略权重后只剩 7.6GB，
必然 OOM。拆成服务之后：显存只占一张卡、各 rank 的请求还能在服务端凑成大 batch。

【接口】
  GET  /health          -> 200 ok
  POST /score           {"responses": [...], "answers": [...]} -> {"probs": [...]}
概率是"回答与标准答案一致"的置信度，口径与 GRPO_stage_rl.py 里的本地实现完全相同，
所以单卡(本地验证器)和多卡(服务)两条路跑出来的奖励可以直接对比。
"""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

VERIFIER_PROMPT = """<Model Response>
{}
</Model Response>

<Reference Answer>
{}
</Reference Answer>

Your task is to evaluate the model response by comparing it to the reference answer. If the model response is correct and aligns with the reference answer, output "True" . If it is incorrect or fails to select the correct option (if options are provided), output "False" . {}"""


class Scorer:
    def __init__(self, path, device, max_len, micro_batch):
        self.device, self.max_len, self.micro_batch = device, max_len, micro_batch
        self.tok = AutoTokenizer.from_pretrained(path)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, num_labels=2, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        ).eval().to(device)
        if getattr(self.model.config, 'pad_token_id', None) is None:
            self.model.config.pad_token_id = self.tok.pad_token_id
        # 单卡单模型，多个 rank 的请求必须排队；GPU 本来也串行执行。
        self.lock = threading.Lock()

    def __call__(self, responses, answers):
        texts = [VERIFIER_PROMPT.format(r or 'I do not know the answer.', a, self.tok.eos_token)
                 for r, a in zip(responses, answers)]
        # 按长度排序再切批：验证器输入长短差好几倍，不排序的话每个 batch 都被最长的
        # 那条撑满 padding，白算一大半。
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        probs = [0.0] * len(texts)
        with self.lock:
            for s in range(0, len(order), self.micro_batch):
                idx = order[s:s + self.micro_batch]
                enc = self.tok([texts[i] for i in idx], return_tensors='pt',
                               add_special_tokens=False, max_length=self.max_len,
                               padding=True, truncation=True).to(self.device)
                with torch.no_grad():
                    p = F.softmax(self.model(**enc).logits, dim=-1)[:, 1].float().tolist()
                for i, v in zip(idx, p):
                    probs[i] = v
        return probs


def make_handler(scorer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def _send(self, code, body=b'', ctype='application/json'):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith('/health'):
                self._send(200, b'ok', 'text/plain')
            else:
                self._send(404)

        def do_POST(self):
            if not self.path.startswith('/score'):
                self._send(404)
                return
            try:
                n = int(self.headers.get('Content-Length', 0))
                req = json.loads(self.rfile.read(n).decode())
                responses, answers = req['responses'], req['answers']
                if len(responses) != len(answers):
                    raise ValueError('responses/answers length mismatch')
                probs = scorer(responses, answers)
                self._send(200, json.dumps({'probs': probs}).encode())
            except Exception as e:  # 让客户端拿到明确报错，而不是超时后自己猜
                self._send(500, json.dumps({'error': f'{type(e).__name__}: {e}'}).encode())

        def log_message(self, *a):  # 默认每条请求打一行，训练时刷屏
            pass

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--verifier_path', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--port', default=28040, type=int)
    p.add_argument('--max_len', default=4000, type=int)
    # 验证器输入通常只有几百 token，32 条一批在 3B 上仍是毫秒级
    p.add_argument('--micro_batch', default=32, type=int)
    args = p.parse_args()

    print(f'loading verifier on {args.device} ...', flush=True)
    scorer = Scorer(args.verifier_path, args.device, args.max_len, args.micro_batch)
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(scorer))
    print(f'VERIFIER_READY http://127.0.0.1:{args.port}/score', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
