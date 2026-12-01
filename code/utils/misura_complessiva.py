#!/usr/bin/env python3
"""
Misura della complessita' di TCN e LSTM (per un singolo giunto).

Calcola:
  - numero di parametri e memoria dei pesi (float32 / int8)
  - RAM di stato/attivazioni in inferenza campione per campione
  - MAC per campione
  - tempo di inferenza su CPU (media, mediana, p99, massimo)
e stampa anche le righe della tabella LaTeX (salvata su file).

La TCN viene valutata in due modalita':
  * streaming: buffer circolari per strato, un campione alla volta
    (e' la modalita' che si userebbe su microcontrollore);
  * finestra completa: si rielabora l'intero campo recettivo a ogni campione
    (come fa il codice di training/predict).

Uso:
  python misura_complessita.py --tcn-ckpt tcn_checkpoint_1.pth \
                               --lstm-ckpt lstm_checkpoint_6.pth --ts 0.001
Se un checkpoint non esiste, si usa la configurazione di default dei tuoi script
(pesi casuali: i tempi non dipendono dai valori dei pesi).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# MODELLI (identici a quelli degli script di training)
# ----------------------------------------------------------------------
class TCN(nn.Module):
    def __init__(self, in_channels, channels, kernel_size, dilations):
        super().__init__()
        layers, c = [], in_channels
        for d in dilations:
            layers += [nn.Conv1d(c, channels, kernel_size, dilation=d), nn.ReLU()]
            c = channels
        self.body = nn.Sequential(*layers)
        self.final = nn.Conv1d(channels, 1, kernel_size=1)
        self.receptive_field = 1 + sum(d * (kernel_size - 1) for d in dilations)

    def forward(self, x):                 # [B, C, L + RF - 1] -> [B, 1, L]
        return self.final(self.body(x))


class LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, hidden=None):    # [B, T, C] -> [B, T, 1]
        out, _ = self.lstm(x, hidden)
        return self.linear(out)


# Configurazione di default (quella dei tuoi script)
DEF_TCN = dict(in_channels=2, channels=24, kernel_size=9, dilations=(1, 6, 36, 216))
DEF_LSTM = dict(input_dim=2, hidden_dim=16, output_dim=1)


def load_tcn(path):
    if path and Path(path).exists():
        ck = torch.load(path, map_location="cpu")
        m = TCN(ck["in_channels"], ck["channels"], ck["kernel_size"], tuple(ck["dilations"]))
        m.load_state_dict(ck["model_state_dict"])
        src = f"checkpoint {path}"
    else:
        m = TCN(**DEF_TCN)
        src = "configurazione di default (pesi casuali)"
    return m.eval(), src


def load_lstm(path):
    if path and Path(path).exists():
        ck = torch.load(path, map_location="cpu")
        m = LSTM(ck["input_dim"], ck["hidden_dim"], ck["output_dim"])
        m.load_state_dict(ck["model_state_dict"])
        src = f"checkpoint {path}"
    else:
        m = LSTM(**DEF_LSTM)
        src = "configurazione di default (pesi casuali)"
    return m.eval(), src


# ----------------------------------------------------------------------
# STATISTICHE ANALITICHE (parametri, memoria, MAC)
# ----------------------------------------------------------------------
def n_params(model):
    return sum(p.numel() for p in model.parameters())


def tcn_stats(model):
    convs = [m for m in model.body if isinstance(m, nn.Conv1d)]
    n_final_in = model.final.in_channels
    RF = model.receptive_field

    # Streaming: un buffer per strato con i (k-1)*d campioni passati dei suoi ingressi
    state = sum(c.in_channels * (c.kernel_size[0] - 1) * c.dilation[0] for c in convs)
    work = 2 * max(c.out_channels for c in convs)          # ping-pong delle attivazioni
    macs_stream = sum(c.in_channels * c.out_channels * c.kernel_size[0] for c in convs)
    macs_stream += n_final_in                              # conv finale 1x1

    # Finestra completa: si calcola l'uscita di un campione ricalcolando tutto il campo recettivo
    L, macs_win, peak = RF, 0, 0
    for c in convs:
        k, d = c.kernel_size[0], c.dilation[0]
        L_out = L - (k - 1) * d
        macs_win += c.in_channels * c.out_channels * k * L_out
        peak = max(peak, c.in_channels * L + c.out_channels * L_out)
        L = L_out
    macs_win += n_final_in * L

    return dict(
        params=n_params(model), receptive_field=RF,
        macs_stream=macs_stream, ram_stream=state + work,
        macs_window=macs_win, ram_window=peak,
        state_floats=state,
    )


def lstm_stats(model):
    H = model.lstm.hidden_size
    I = model.lstm.input_size
    O = model.linear.out_features
    macs = 4 * H * (I + H) + H * O          # 4 gate (ingresso + ricorrenza) + uscita lineare
    ram = 2 * H + 4 * H                     # stato (h, c) + pre-attivazioni dei 4 gate
    return dict(params=n_params(model), macs=macs, ram=ram, state_floats=2 * H)


def kib(n_elems, bytes_per_elem):
    return n_elems * bytes_per_elem / 1024.0


# ----------------------------------------------------------------------
# TCN IN STREAMING (un campione alla volta, con buffer per strato)
# ----------------------------------------------------------------------
class StreamingTCN:
    def __init__(self, model):
        self.layers = []
        for c in [m for m in model.body if isinstance(m, nn.Conv1d)]:
            k, d = c.kernel_size[0], c.dilation[0]
            buf = torch.zeros(c.in_channels, (k - 1) * d + 1)
            self.layers.append((c.weight.detach(), c.bias.detach(), d, buf))
        self.fw = model.final.weight.detach().view(-1)
        self.fb = model.final.bias.detach()

    def reset(self):
        for *_, buf in self.layers:
            buf.zero_()

    def step(self, x):                      # x: [C] -> uscita scalare
        for W, b, d, buf in self.layers:
            buf[:, :-1] = buf[:, 1:].clone()
            buf[:, -1] = x
            taps = buf[:, ::d]              # [Cin, k]
            x = torch.relu(torch.tensordot(W, taps, dims=([1, 2], [0, 1])) + b)
        return torch.dot(self.fw, x) + self.fb


# ----------------------------------------------------------------------
# VERIFICHE DI EQUIVALENZA
# ----------------------------------------------------------------------
@torch.no_grad()
def check_tcn_streaming(model, T=300):
    RF = model.receptive_field
    C = model.body[0].in_channels
    x = torch.randn(1, C, RF - 1 + T)
    ref = model(x).view(-1)                                  # [T]
    st = StreamingTCN(model)
    out = torch.stack([st.step(x[0, :, n]) for n in range(x.shape[2])]).view(-1)
    return float((out[RF - 1:] - ref).abs().max())


@torch.no_grad()
def check_lstm_step(model, T=200):
    x = torch.randn(1, T, model.lstm.input_size)
    ref = model(x).view(-1)
    h, outs = None, []
    for t in range(T):
        o, h = model.lstm(x[:, t:t + 1], h)
        outs.append(model.linear(o).view(-1))
    return float((torch.cat(outs) - ref).abs().max())


# ----------------------------------------------------------------------
# BENCHMARK
# ----------------------------------------------------------------------
@torch.inference_mode()
def bench(fn, n_iter, warmup):
    for _ in range(warmup):
        fn()
    t = np.empty(n_iter)
    for i in range(n_iter):
        t0 = time.perf_counter_ns()
        fn()
        t[i] = (time.perf_counter_ns() - t0) / 1e3          # microsecondi
    return dict(median=float(np.median(t)), mean=float(t.mean()),
                p99=float(np.percentile(t, 99)), max=float(t.max()))


def fmt(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tcn-ckpt", default="tcn_checkpoint_1.pth")
    ap.add_argument("--lstm-ckpt", default="lstm_checkpoint_6.pth")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--ts", type=float, default=None, help="periodo di campionamento del controllore [s]")
    ap.add_argument("--joints", type=int, default=7, help="numero di modelli eseguiti in sequenza")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="complessita_modelli.tex")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    tcn, src_t = load_tcn(a.tcn_ckpt)
    lstm, src_l = load_lstm(a.lstm_ckpt)
    print(f"TCN : {src_t}\nLSTM: {src_l}\nThread CPU: {a.threads}\n")

    # --- statistiche analitiche ---
    st, sl = tcn_stats(tcn), lstm_stats(lstm)
    print(f"Campo recettivo TCN: {st['receptive_field']} campioni")

    # --- verifiche di correttezza delle implementazioni a un campione ---
    e_t = check_tcn_streaming(tcn)
    e_l = check_lstm_step(lstm)
    print(f"Verifica TCN streaming vs modello: errore max {e_t:.2e}")
    print(f"Verifica LSTM passo-passo vs sequenza: errore max {e_l:.2e}")
    if e_t > 1e-4 or e_l > 1e-4:
        print("ATTENZIONE: le implementazioni a un campione non coincidono con il modello.")
    print()

    # --- tempi ---
    C = tcn.body[0].in_channels
    stream = StreamingTCN(tcn)
    xs = torch.randn(C)
    x_win = torch.randn(1, C, st["receptive_field"])
    x_l = torch.randn(1, 1, lstm.lstm.input_size)
    h = [None]

    def lstm_step():
        o, h[0] = lstm.lstm(x_l, h[0])
        return lstm.linear(o)

    t_l = bench(lstm_step, a.iters, a.warmup)
    t_ts = bench(lambda: stream.step(xs), a.iters, a.warmup)
    t_tw = bench(lambda: tcn(x_win), max(a.iters // 10, 50), max(a.warmup // 10, 10))

    # --- report a terminale ---
    rows = [
        ("Parametri", st["params"], sl["params"], st["params"]),
        ("Pesi float32 [KiB]", kib(st["params"], 4), kib(sl["params"], 4), kib(st["params"], 4)),
        ("Pesi int8 [KiB]", kib(st["params"], 1), kib(sl["params"], 1), kib(st["params"], 1)),
        ("RAM stato+attivazioni f32 [KiB]", kib(st["ram_stream"], 4), kib(sl["ram"], 4), kib(st["ram_window"], 4)),
        ("MAC per campione", st["macs_stream"], sl["macs"], st["macs_window"]),
        ("Tempo mediano [us]", t_ts["median"], t_l["median"], t_tw["median"]),
        ("Tempo medio [us]", t_ts["mean"], t_l["mean"], t_tw["mean"]),
        ("Tempo p99 [us]", t_ts["p99"], t_l["p99"], t_tw["p99"]),
        ("Tempo massimo [us]", t_ts["max"], t_l["max"], t_tw["max"]),
    ]
    print(f"{'':36s}{'TCN stream':>14s}{'LSTM':>14s}{'TCN finestra':>16s}")
    for name, v1, v2, v3 in rows:
        print(f"{name:36s}{v1:14,.1f}{v2:14,.1f}{v3:16,.1f}")

    if a.ts:
        print(f"\nOccupazione del periodo Ts = {a.ts*1e3:g} ms (mediana, {a.joints} modelli in sequenza):")
        for nome, t in [("TCN stream", t_ts), ("LSTM", t_l), ("TCN finestra", t_tw)]:
            tot = t["median"] * 1e-6 * a.joints
            print(f"  {nome:14s} {tot*1e3:9.3f} ms  ->  {100*tot/a.ts:8.1f} % di Ts")

    print("\nNota: i tempi su PC (Python) servono solo al confronto relativo tra i modelli;"
          " la misura valida per la tesi e' quella sul microcontrollore (contatore di cicli).")

    # --- tabella LaTeX ---
    tex = rf"""\begin{{table}}[htbp]
\centering
\caption{{Complessita' e costo computazionale dei modelli (per giunto). Tempi misurati su CPU, un campione per volta.}}
\label{{tab:complessita}}
\begin{{tabular}}{{lccc}}
\toprule
 & LSTM & TCN (streaming) & TCN (finestra) \\
\midrule
Parametri & {sl['params']} & {st['params']} & {st['params']} \\
Memoria pesi, float32 [KiB] & {fmt(kib(sl['params'],4))} & {fmt(kib(st['params'],4))} & {fmt(kib(st['params'],4))} \\
Memoria pesi, int8 [KiB] & {fmt(kib(sl['params'],1))} & {fmt(kib(st['params'],1))} & {fmt(kib(st['params'],1))} \\
RAM stato/attivazioni [KiB] & {fmt(kib(sl['ram'],4))} & {fmt(kib(st['ram_stream'],4))} & {fmt(kib(st['ram_window'],4))} \\
MAC per campione & {sl['macs']} & {st['macs_stream']} & {st['macs_window']} \\
Tempo mediano PC [$\mu$s] & {fmt(t_l['median'])} & {fmt(t_ts['median'])} & {fmt(t_tw['median'])} \\
Tempo p99 PC [$\mu$s] & {fmt(t_l['p99'])} & {fmt(t_ts['p99'])} & {fmt(t_tw['p99'])} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    Path(a.out).write_text(tex, encoding="utf-8")
    print(f"\nTabella LaTeX salvata in: {a.out}")


if __name__ == "__main__":
    main()