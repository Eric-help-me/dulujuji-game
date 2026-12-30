"""Create a consistent CPU/GPU hand-off archive without editing the active run."""
from trainer import root,rd,ck,model,get,P
import sys,zipfile,hashlib,os
s=get(root/'latest.json');n=s['round'];ref=s['reference']
out=P(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')/f'Dulujuji-Reach-R{n}.zip'
out.parent.mkdir(parents=True,exist_ok=True)
tmp=out.with_suffix('.zip.tmp')
manifest=[]
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 def put(name,data):
  z.writestr('reach-live/'+str(name),data)
  manifest.append(hashlib.sha256(data).hexdigest()+'  '+str(name))
 def add(p):
  p=P(p)
  if p.is_file():put(p,p.read_bytes())
  else:
   for a in sorted(p.rglob('*')):
    if a.is_file() and '__pycache__' not in a.parts:put(a,a.read_bytes())
 for t in 'cpp python dulu licenses tools results katago build-engine.sh gtp.cfg LICENSE CONTRIBUTORS Compiling.md cpuverify.cfg cycle.sh ensure.sh trainer.py ingest.py dotdata.py pack.py'.split():add(t)
 put('README-R2.md',P('README.md').read_bytes() if not P('README-R2.md').exists() else P('README-R2.md').read_bytes())
 put('analyse.py',__import__('re').sub(r'work/reach/models/Reach-R[0-9]+/',f'work/reach/models/Reach-R{n}/',P('analyse.py').read_text()).encode())
 for j in {2,n,ref}:
  add(model(j))
 add(ck(n))
 put('work/reach/train/checkpoint.ckpt',ck(n).read_bytes())
 put(f'work/reach/models/Reach-R{n}/model.bin.gz',model(n).read_bytes())
 for j in range(max(0,n-16),n):
  d=P('work/reach/selfplay')/('random' if j==0 else f'Reach-R{j}')
  if d.is_dir():add(d)
 for j in range(max(n-30,3),n+1):
  for f in ['summary.json','shuffle.log','dot-review.json','dot-proof.json','batch.json','eval.json','play.cfg','match.cfg','arena','reload.log','train.log','play.log']:
   p=rd(j)/f
   if p.exists():add(p)
 if (rd(n)/'dot-ledger.json').exists():add(rd(n)/'dot-ledger.json')
 add(root/'latest.json')
 if (root/'last_eval.json').is_file() and get(root/'last_eval.json')['candidate']<=n:add(root/'last_eval.json')
 put('README.md',f"""# 堵路狙击 · Reach R{n}

10×10，KataGomo Dulujuji，b4c32。累计完成 {s['games']} 局自博弈，生成 {s['rows']} 行，训练实际使用 {s['samples']} 个样本（含重采样）。当前断点是最新训练轮，评测基准为 R{ref}，没有假定每一轮都变强。R2 及更早记录见 README-R2.md。live/latest.json 为本包进度。对局评测用每个子动作 24 次访问、黑白各 24 局，候选至少胜 27 局才更新对手。评测与自博弈分开，保留最近窗口，旧局会轮换移出。

## 双机数据
只以 live/latest.json 指向轮次的 dot-ledger.json 为已提交 Dot 数据账本（无账本时尚未接入）。累计局数含已提交的 Dot 局数。本机每轮 256 局不变。Dot 的数据包只放在 live/dot/inbox/，每轮最多接收一个，首次最多 64 局。仅导入数据，检查来源、权重哈希和样本，未提交的批次不计数。自博弈行数按进入回放池统计，训练另有抽样。
## 试棋与断点

Linux x86-64，兼容 AVX2、FMA 和 libzip.so.5。在解压根目录执行 chmod +x katago 后运行 python3 analyse.py --visits 128。
推理文件为 work/reach/models/Reach-R{n}/model.bin.gz，完整续训状态为 work/reach/train/checkpoint.ckpt。含主网络、SWA 和优化器。仅加载可信的断点。

## 两种续训方式，分别解压至独立目录使用

- CPU 下需安装 PyTorch 2.5.1、NumPy、packaging 和上述引擎依赖。在前台运行 bash ensure.sh。CPU 脚本以 live/latest.json 指向的 live/R目录为准，work/reach/train 为打包时的副本。另开终端用 python3 trainer.py status 查看。创建 STOP 文件即可安全中断，确认进程退出后移除 STOP 文件再运行即可恢复。运行 python3 pack.py . 打包当前已完成轮次。
- GPU 在未启动过 CPU 脚本的解压目录下运行 unset DULU_OUT 后运行 GAMES=512 bash dulu/run.sh round reach。环境和编译依赖见 README-R2.md。GPU 用 work/reach 目录，单次执行一轮，未在实际 CUDA 机器上测试。GPU 续训后请直接从 work/reach 导出，不要用 CPU 的 pack.py。

压缩包不含 PyTorch 安装文件。可用 sha256sum -c SHA256SUMS 核对解压后的文件。
""".encode())
 z.writestr('reach-live/SHA256SUMS','\n'.join(manifest)+'\n')
assert get(root/'latest.json')['round']==n
with zipfile.ZipFile(tmp) as z:
 assert not z.testzip() and len(z.namelist())==len(set(z.namelist()))
 assert z.read('reach-live/live/latest.json')== (root/'latest.json').read_bytes()
if out.exists():raise FileExistsError(out)
os.replace(tmp,out);print(out,out.stat().st_size)
