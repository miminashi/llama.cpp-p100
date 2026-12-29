#!/usr/bin/env python3
# usage: figs.py OUT_DIR ; mechanism figures for docs/p100-optimizations.md (ja, en), style from llama.cpp-m10
import sys
O = sys.argv[1]
B, OR, G, T, W, LB, LO, X = '#2f6fb5', '#c8641b', '#59626f', '#1d2430', '#ffffff', '#e6eef7', '#fbeee3', '#b8bec7'

class S:
    def __init__(s, name, L, h, ja, en, w=840):
        s.e = L == 'en'; s.n = name + ('_en' if s.e else '')
        s.o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="\'Noto Sans CJK JP\',\'Hiragino Sans\',\'Yu Gothic\',Meiryo,sans-serif" role="img"><title>{en if s.e else ja}</title><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="{G}"/></marker></defs><rect width="{w}" height="{h}" fill="{W}"/>']
    def m(s, ja, en): return en if s.e else ja
    def t(s, x, y, m, sz=13, c=T, a='start', b=False):
        m = m.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        s.o.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}" text-anchor="{a}"' + (' font-weight="700"' if b else '') + f'>{m}</text>')
    def r(s, x, y, w, h, f=W, k=B, d=''):
        s.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{f}" stroke="{k}" stroke-width="1.5"' + (f' stroke-dasharray="{d}"' if d else '') + '/>')
    def box(s, x, y, w, h, m, f=W, k=T, c=T, sz=13, d=''):
        s.r(x, y, w, h, f, k, d); p = m.split('\n')
        for j, q in enumerate(p): s.t(x + w/2, y + h/2 + 5 - 9*(len(p) - 1) + 18*j, q, sz, c, 'middle')
    def a(s, x1, y1, x2, y2): s.o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{G}" stroke-width="1.8" marker-end="url(#a)"/>')
    def l(s, y): s.o.append(f'<line x1="20" y1="{y}" x2="820" y2="{y}" stroke="{X}" stroke-width="1.2"/>')
    def head(s, y, after, ja, en):
        s.t(20, y, s.m('変更後', 'After') if after else s.m('変更前', 'Before'), 16, b=True); s.t(88, y, s.m(ja, en), 13, G)
    def save(s): open(f'{O}/{s.n}.svg', 'w').write('\n'.join(s.o) + '</svg>\n')

def fp16(L):
    s = S('k1_fp16', L, 350, 'fp16 での内積', 'Dot product with fp16')
    s.head(26, 0, '入力を 8 bit 整数に変換し、整数の積を 1 バイトずつ計算する', 'Converts the input to 8-bit integers and multiplies one byte at a time')
    s.box(20, 44, 120, 44, s.m('入力 (fp32)', 'input (fp32)')); s.a(142, 66, 174, 66)
    s.box(178, 44, 170, 44, s.m('8 bit 整数に変換', 'convert to int8'), LO, OR); s.a(350, 66, 416, 84)
    s.box(178, 100, 170, 44, s.m('重み 4 個', '4 weights'), B, B, W); s.a(350, 122, 416, 104)
    for i in range(4): s.box(420 + i*50, 72, 46, 44, f'{i+1}', LO, OR)
    s.t(518, 138, s.m('掛け算を 4 回', '4 multiplications'), 12, G, 'middle'); s.a(622, 94, 656, 94)
    s.box(660, 72, 160, 44, s.m('足して倍率を掛ける', 'add and scale'))
    s.l(172)
    s.head(204, 1, '重みを fp16 に直し、1 命令で 2 個ずつ計算する', 'Converts the weights to fp16 and computes 2 products per instruction')
    s.box(20, 222, 120, 44, s.m('入力 (fp32)', 'input (fp32)')); s.a(142, 244, 174, 244)
    s.box(178, 222, 170, 44, s.m('fp16 に変換', 'convert to fp16'), LB, B); s.a(350, 244, 416, 262)
    s.box(20, 284, 120, 44, s.m('重み 4 個', '4 weights'), B, B, W); s.a(142, 306, 174, 306)
    s.box(178, 284, 170, 44, s.m('バイトの並べ替えだけで\nfp16 にする', 'to fp16 by moving\nbytes only'), LB, B, sz=12); s.a(350, 306, 416, 288)
    for i in range(2): s.box(420 + i*100, 252, 96, 44, f'{2*i+1}, {2*i+2}', B, B, W)
    s.t(518, 318, s.m('fp16 の積和 (FMA) を 2 回', '2 fp16 multiply-adds (FMA)'), 12, G, 'middle'); s.a(622, 274, 656, 274)
    s.box(660, 252, 160, 44, s.m('区切りごとに\nfp32 で合計', 'sum each group\nin fp32'), sz=12)
    s.save()

def moe(L):
    s = S('k2_one_launch', L, 400, 'MoE の計算を 1 回の起動にまとめる', 'All experts in one launch')
    s.head(26, 0, 'CPU が expert の番号を読み、expert ごとに計算を起動する', 'The CPU reads the expert numbers and launches a product for each expert')
    s.box(20, 46, 130, 50, s.m('GPU: 番号を\n決める', 'GPU: choose\nexperts')); s.a(152, 71, 178, 71)
    s.box(182, 46, 140, 50, s.m('CPU: 待って\n番号を読む', 'CPU: wait and\nread numbers'), LO, OR); s.a(324, 71, 350, 71)
    for i, e in enumerate((3, 17, 42, 58)):
        s.box(354 + i*104, 46, 92, 50, f'expert {e}', LO, OR)
    s.t(790, 77, '...', 18, G, 'middle')
    s.t(354, 118, s.m('使う expert の数だけ起動する', 'one launch for every expert in use'), 12, G)
    s.l(142)
    s.head(174, 1, 'GPU が仕事の表を作り、全 expert を 1 回の起動で計算する', 'The GPU makes a table of the work, then computes all experts in one launch')
    s.box(20, 194, 130, 50, s.m('GPU: 番号を\n決める', 'GPU: choose\nexperts')); s.a(152, 219, 178, 219)
    s.box(182, 194, 140, 50, s.m('GPU: 数えて\n表を作る', 'GPU: count and\nmake the table'), LB, B); s.a(324, 219, 350, 219)
    s.r(354, 190, 466, 188, W, B)
    s.t(366, 210, s.m('1 回の起動', 'one launch'), 13, B, b=True)
    s.t(366, 230, s.m('表の 1 行 = 1 つの expert の、最大 16 token 分', 'one row of the table = up to 16 tokens of one expert'), 12, G)
    for j, (e, c) in enumerate(((3, 16), (3, 5), (17, 9), (42, 12))):
        y = 242 + j*32
        s.t(366, y + 17, f'expert {e}', 12)
        for i in range(16): s.r(440 + i*22, y + 3, 18, 18, B if i < c else W, B if i < c else X)
    s.t(20, 292, s.m('重みは fp32 / fp16 に戻して', 'The weights are converted'), 12, G)
    s.t(20, 310, s.m('レジスタに置き、同じ行の', 'once into registers and used'), 12, G)
    s.t(20, 328, s.m('token 全部で使い回す', 'for all tokens of the row'), 12, G)
    s.save()

def sparse(L):
    s = S('k3_sparse', L, 350, '選ばれた行だけの attention', 'Attention over the selected rows only')
    sel = {3, 9, 10, 22, 31, 32, 44, 53, 58, 63}
    s.head(26, 0, '文脈の全 token の K と V を読み、選ばれなかった分は mask で捨てる', 'Reads K and V of the whole context, a mask drops the rows that were not selected')
    s.t(20, 62, s.m('K と V', 'K and V'), 13)
    for i in range(64): s.r(90 + i*11.4, 46, 9, 26, B if i in sel else LO, B if i in sel else OR)
    s.t(90, 92, s.m('橙: 読んで計算するが、結果には使わない', 'orange: read and computed, but not used in the result'), 12, G)
    s.l(114)
    s.head(146, 1, '選ばれた行の番号の表を作り、その行だけを読む', 'Makes a table of the selected rows and reads only those')
    s.t(20, 182, s.m('K と V', 'K and V'), 13)
    for i in range(64): s.r(90 + i*11.4, 166, 9, 26, B if i in sel else W, B if i in sel else X)
    s.t(20, 222, s.m('計算', 'computed'), 13)
    for i in range(10): s.r(90 + i*11.4, 206, 9, 26, B, B)
    s.t(220, 224, s.m('質問の token ごとに、選ばれる行は違う', 'each query token has its own selected rows'), 12, G)
    s.t(20, 266, s.m('1 token の計算で読む行数 (文脈 65536)', 'Rows read for one query token (context 65536)'), 13, b=True)
    s.t(20, 292, s.m('変更前', 'before'), 12, G); s.r(90, 280, 640, 16, LO, OR); s.t(738, 293, '65536', 12)
    s.t(20, 320, s.m('変更後', 'after'), 12, G); s.r(90, 308, 20, 16, B, B); s.t(118, 321, s.m('最大 2051', 'at most 2051'), 12)
    s.save()

def f16cache(L):
    s = S('k4_f16_cache', L, 380, 'fp16 の重みを VRAM に置いておく', 'fp16 copies of the weights in free VRAM')
    s.head(26, 0, '行列積のたびに、量子化された重みを fp16 に展開する', 'Expands the quantized weights to fp16 for every matrix product')
    for i in range(3):
        x = 20 + i*272
        s.box(x, 46, 122, 46, s.m('fp16 に展開', 'expand to fp16'), LO, OR); s.box(x + 128, 46, 122, 46, s.m('行列積', 'matrix product'), LB, B)
        s.t(x + 125, 110, s.m(f'{i+1} 回目', f'batch {i+1}'), 12, G, 'middle')
    s.l(132)
    s.head(164, 1, '最初の 1 回だけ展開して転置し、余った VRAM に残す', 'Expands and transposes once, and keeps the result in free VRAM')
    s.box(20, 184, 122, 46, s.m('fp16 に展開\nして転置', 'expand and\ntranspose'), LO, OR); s.a(144, 207, 166, 207)
    s.box(170, 184, 120, 46, s.m('VRAM に残す', 'keep in VRAM'), B, B, W)
    for i in range(3):
        x = 350 + i*160; s.a(292, 207, 346, 207) if i == 0 else None
        s.box(x, 184, 122, 46, s.m('行列積', 'matrix product'), LB, B); s.t(x + 61, 248, s.m(f'{i+1} 回目', f'batch {i+1}'), 12, G, 'middle')
    s.t(20, 288, s.m('行列積だけの時間の例 (cuBLAS、重み 5120 x 4352)', 'Time of the product alone (cuBLAS, example with 5120 x 4352 weights)'), 13, b=True)
    s.t(20, 314, s.m('元の並び', 'original order'), 12, G); s.r(130, 302, 505, 16, LO, OR); s.t(643, 315, '2523 us', 12)
    s.t(20, 342, s.m('転置した並び', 'transposed'), 12, G); s.r(130, 330, 288, 16, B, B); s.t(426, 343, '1439 us', 12)
    s.t(20, 368, s.m('2 つの並びの結果は、試した 7 つの形すべてで bit 単位で同じ', 'Both orders gave bit-identical results for all 7 shapes that were tested'), 12, G)
    s.save()

def graphs(L):
    s = S('l1_graphs', L, 260, '手順を記録して再生する', 'Record the steps and replay them')
    s.head(26, 0, 'CPU がカーネルを 1 つずつ起動する', 'The CPU launches the kernels one by one')
    for k, y in ((0, 46), (1, 84)): s.t(20, y + 20, 'CPU' if k == 0 else 'GPU', 13)
    for i in range(9):
        s.r(70 + i*82, 46, 34, 30, LO, OR); s.r(104 + i*82, 84, 44, 30, B, B)
    s.t(104, 132, s.m('GPU は次の起動を待つことがある', 'the GPU can wait for the next launch'), 12, G)
    s.l(150)
    s.head(182, 1, '記録しておいたカーネルの並びを、1 回の呼び出しで実行する', 'One call runs the recorded list of kernels')
    s.t(20, 222, 'CPU', 13); s.r(70, 202, 60, 30, LO, OR); s.t(150, 222, 'GPU', 13)
    for i in range(9): s.r(190 + i*46, 202, 43, 30, B, B)
    s.t(630, 222, s.m('すき間が減る', 'fewer gaps'), 12, G)
    s.save()

def upload(L):
    s = S('l2_async_input', L, 300, '入力の書き込みで待たない', 'Input uploads without waiting')
    s.head(26, 0, '小さい入力を 1 つ送るたびに、CPU が完了を待つ (1 回の計算で 50-70 回)', 'The CPU waits after every small input (50 to 70 times per decode)')
    s.t(20, 66, 'CPU', 13)
    for i in range(6):
        s.box(70 + i*96, 46, 34, 32, s.m('送', 'send'), LB, B, sz=11); s.box(106 + i*96, 46, 54, 32, s.m('待つ', 'wait'), LO, OR, sz=11)
    s.a(648, 62, 672, 62); s.box(676, 46, 144, 32, s.m('GPU の計算', 'GPU work'), B, B, W)
    s.l(108)
    s.head(140, 1, '入力をホストメモリに写して送り始めるだけで、CPU は次へ進む', 'The CPU copies the inputs to host memory, starts the uploads and goes on')
    s.t(20, 180, 'CPU', 13)
    for i in range(6): s.box(70 + i*37, 160, 34, 32, s.m('送', 'send'), LB, B, sz=11)
    s.box(294, 160, 150, 32, s.m('計算を発行', 'submit the work'), W, T)
    s.t(20, 226, s.m('転送', 'upload'), 13); s.r(110, 206, 212, 32, LO, OR); s.t(216, 226, s.m('専用のストリーム', 'separate stream'), 12, T, 'middle')
    s.t(20, 272, 'GPU', 13); s.box(332, 252, 144, 32, s.m('GPU の計算', 'GPU work'), B, B, W); s.a(316, 240, 338, 252)
    s.t(490, 272, s.m('転送の完了は GPU の側で待つ', 'the GPU waits for the uploads, not the CPU'), 12, G)
    s.save()

def mtp_round(L):
    s = S('l3_catch_up', L, 260, 'MTP の追いつきを次の下書きにまとめる', 'The catch-up joins the next draft')
    n = (s.m('下書き 1', 'draft 1'), s.m('下書き 2', 'draft 2'), s.m('3 token の検証', 'verify 3 tokens'), s.m('追いつき', 'catch-up'))
    s.head(26, 0, '検証のあと、確定した token を MTP の層にもう一度読ませる', 'After the check, the MTP layer reads the accepted tokens in a separate step')
    x = 20
    for m, w, f, k in ((n[0], 110, LB, B), (n[1], 110, LB, B), (n[2], 320, W, T), (n[3], 110, LO, OR)):
        s.box(x, 46, w - 4, 44, m, f, k); x += w
    s.t(x + 6, 72, s.m('MTP の計算は 3 回', 'MTP runs 3 times'), 13, G)
    s.l(122)
    s.head(154, 1, '確定した token を、次の下書き 1 と一緒に読ませる', 'The accepted tokens are read together with the next draft 1')
    x = 20
    for m, w, f, k in ((s.m('追いつき\n+ 下書き 1', 'catch-up\n+ draft 1'), 124, LB, B), (n[1], 110, LB, B), (n[2], 320, W, T)):
        s.box(x, 174, w - 4, 44, m, f, k, sz=12); x += w
    s.t(x + 6, 200, s.m('MTP の計算は 2 回', 'MTP runs 2 times'), 13, G)
    s.t(20, 246, s.m('幅は実際の時間とは一致しない', 'The widths do not show real times'), 12, G)
    s.save()

def prefill(L):
    s = S('l4_prefill', L, 330, 'プロンプトを読む間の MTP の層', 'The MTP layer while reading a prompt')
    steps = [s.m('token と\n隠れ状態', 'token + hidden\nstate'), s.m('K と V', 'K and V'), 'attention', 'MoE', s.m('出力', 'output')]
    for y, after in ((46, 0), (196, 1)):
        if after: s.l(154)
        s.head(26 + 156*after, after, 'K と V をキャッシュに書いたら終わる (後で使うのはこれだけ)' if after else '層を最後まで計算するが、出力は誰も使わない',
               'Stops after K and V, only the cache is used later' if after else 'Computes the whole layer, but nobody uses the output')
        y = y + (4 if after else 0)
        for i, m in enumerate(steps):
            x = 20 + i*164; off = after and i >= 2
            s.box(x, y, 136, 46, m, W if off else (LB if i < 2 else LO), X if off else (B if i < 2 else OR), '#9aa1ab' if off else T, d='5 4' if off else '')
            if i < 4 and not (after and i >= 1): s.a(x + 138, y + 23, x + 162, y + 23)
        s.a(252, y + 48, 252, y + 68); s.box(184, y + 72, 136, 26, s.m('KV キャッシュ', 'KV cache'), B, B, W)
    s.save()

def shape(L):
    s = S('l5_constant_shape', L, 330, '下書きの形をそろえる', 'A constant shape for the drafts')
    s.head(26, 0, '下書きの token 数が毎回変わり、計算の手順を作り直す', 'The number of tokens changes, so the list of steps is made again')
    s.head(182, 1, '捨てる token を足して常に 4 個にし、同じ手順を使い回す', 'Adds tokens that are thrown away, so there are always 4 and the steps are reused')
    s.l(150)
    for y, after in ((46, 0), (202, 1)):
        for j, n in enumerate((4, 1, 2, 1, 3, 1)):
            x = 20 + j*134
            for i in range(4):
                if i < n: s.r(x + i*28, y, 24, 24, B, B)
                elif after: s.r(x + i*28, y, 24, 24, W, X, '4 3')
            s.box(x, y + 34, 108, 28, s.m('使い回す', 'reuse') if after else s.m('作り直す', 'make again'), LB if after else LO, B if after else OR, sz=12)
            s.t(x + 54, y + 82, s.m(f'下書き {j%2+1}', f'draft {j%2+1}'), 12, G, 'middle')
    s.t(20, 312, s.m('点線: 足した token。本物より後ろの位置に置くので結果に影響せず、計算のあとで消す', 'dashed: added tokens. They come after the real ones, so they do not change the result, and are removed afterwards'), 12, G)
    s.save()

def flat(L):
    s = S('g1_flat', L, 400, 'flat 集計', 'Flat AllReduce')
    s.t(20, 26, s.m('4 枚の値を、ホストメモリを使って 1 回のカーネルで合計する', 'One kernel sums the values of 4 GPUs through host memory'), 16, b=True)
    s.t(20, 58, s.m('1. 自分の値を書く', '1. write own values'), 13, B, b=True)
    s.t(330, 58, s.m('2. 4 枚分の通番がそろうのを待つ', '2. wait for all 4 sequence numbers'), 13, B, b=True)
    s.t(600, 58, s.m('3. 他の 3 枚の値を読んで足す', '3. read the other 3 and add'), 13, B, b=True)
    s.r(320, 74, 250, 200, W, G, '5 4'); s.t(445, 294, s.m('ホストメモリ', 'host memory'), 12, G, 'middle')
    for g in range(4):
        y = 84 + g*47
        s.box(20, y, 110, 36, f'GPU {g}', LB, B); s.a(132, y + 18, 326, y + 18)
        s.box(330, y, 150, 36, s.m(f'GPU {g} の値', f'values of GPU {g}'), LO, OR, sz=12); s.box(486, y, 76, 36, s.m('通番', 'number'), W, OR, sz=12)
        s.a(572, y + 18, 676, 174) if g != 1 else None
    s.box(680, 144, 140, 60, s.m('GPU 1:\n合計', 'GPU 1:\nsum'), B, B, W)
    s.t(600, 246, s.m('GPU 1 の例。自分の値は', 'Example for GPU 1. Its own values'), 12, G); s.t(600, 264, s.m('手元の VRAM から読む', 'come from its own VRAM'), 12, G)
    s.l(312)
    s.t(20, 340, s.m('読み出しを重ねる', 'Overlapping the reads'), 13, b=True)
    s.t(20, 366, s.m('変更前', 'before'), 12, G); s.t(420, 366, s.m('変更後', 'after'), 12, G)
    for i in range(3): s.r(80 + i*100, 354, 96, 14, LO, OR); s.r(480 + i*14, 334 + i*18, 96, 14, B, B)
    s.t(80, 390, s.m('1 つ読んでから次を読む', 'reads one after the other'), 12, G); s.t(630, 366, s.m('3 つを続けて出し、1 回で', 'starts 3 reads at once,'), 12, G); s.t(630, 384, s.m('16 バイトずつ読む', '16 bytes at a time'), 12, G)
    s.save()

def experts(L):
    s = S('g2_experts', L, 420, 'expert の割り当てと複製', 'Assignment and copies of the experts')
    s.t(20, 26, s.m('1. expert を番号ごとに GPU へ割り当て、隣の GPU の分も複製で持つ', '1. Each GPU gets whole experts, and a copy of those of the next GPU'), 14, b=True)
    n = 'ABCD'
    for g in range(4):
        x = 20 + g*204
        s.r(x, 44, 188, 76, W, T); s.t(x + 10, 62, f'GPU {g}', 13, b=True)
        s.box(x + 10, 72, 82, 36, s.m(f'組 {n[g]}', f'set {n[g]}'), B, B, W); s.box(x + 98, 72, 82, 36, s.m(f'{n[(g+1)%4]} の複製', f'copy of {n[(g+1)%4]}'), LB, B, sz=12, d='5 4')
    s.t(20, 156, s.m('2. プロンプト処理では、token の偏りをバッチごとにならす (仕事量は例)', '2. For prompts, the load is balanced for every batch (example loads)'), 14, b=True)
    load = [200, 60, 90, 50]; mean = sum(load)/4
    x0 = [0]
    for v in load[:-1]: x0.append(x0[-1] + mean - v)
    lo = min(x0); give = [v - lo for v in x0]     # set r gives give[r] to GPU r - 1, as in plan_replica()
    s.head(190, 0, '一番忙しい GPU を、ほかの GPU が待つ', 'The other GPUs wait for the busiest one'); s.head(304, 1, '隣の組の一部を引き受ける', 'A GPU takes a part of the next set')
    for g in range(4):
        s.t(20 + (g % 2)*410, 216 + (g//2)*28, f'GPU {g}', 12, G); s.r(70 + (g % 2)*410, 204 + (g//2)*28, load[g]*1.5, 16, LO, OR)
        a, b = load[g] - give[g], give[(g + 1) % 4]
        x, y = 70 + (g % 2)*410, 320 + (g//2)*28
        s.t(x - 50, y + 12, f'GPU {g}', 12, G); s.r(x, y, a*1.5, 16, B, B)
        if b > 0: s.r(x + a*1.5, y, b*1.5, 16, LB, B)
    s.t(20, 398, s.m('濃い青: 自分の組、薄い青: 複製で引き受けた分。生成のような少数の token では、複製を使わない', 'dark: own set, light: work taken with a copy. The copies are not used for a few tokens, as in generation'), 12, G)
    s.save()

def heads(L):
    s = S('g3_heads', L, 340, 'attention を 4 枚で分担する', 'Sharing the attention over 4 GPUs')
    s.head(26, 0, 'K/V head が 2 個なので、4 枚のうち 2 枚だけが計算する', 'There are 2 K/V heads, so only 2 of the 4 GPUs compute')
    s.head(182, 1, 'K/V head を 2 枚ずつに複製し、Q head を 4 等分する', 'Each K/V head is on 2 GPUs, and the Q heads are split into 4 parts')
    s.l(150)
    for g in range(4):
        x = 20 + g*204
        s.r(x, 44, 188, 90, W, T); s.t(x + 10, 62, f'GPU {g}', 13, b=True)
        if g < 2: s.box(x + 10, 70, 168, 24, f'K/V head {g}', B, B, W, 12); s.box(x + 10, 100, 168, 24, s.m('Q head の 1/2', '1/2 of the Q heads'), LO, OR, sz=12)
        else: s.t(x + 94, 98, s.m('仕事なし', 'no work'), 13, '#9aa1ab', 'middle')
        s.r(x, 200, 188, 90, W, T); s.t(x + 10, 218, f'GPU {g}', 13, b=True)
        s.box(x + 10, 226, 168, 24, f'K/V head {g//2}' + (s.m(' (複製)', ' (copy)') if g % 2 else ''), LB if g % 2 else B, B, T if g % 2 else W, 12, '5 4' if g % 2 else '')
        s.box(x + 10, 256, 168, 24, s.m('Q head の 1/4', '1/4 of the Q heads'), LO, OR, sz=12)
    s.t(20, 318, s.m('一番忙しい GPU の仕事が半分になる', 'The busiest GPU has half of the work'), 13, G)
    s.save()

for L in ('ja', 'en'):
    for f in (fp16, moe, sparse, f16cache, graphs, upload, mtp_round, prefill, shape, flat, experts, heads): f(L)
