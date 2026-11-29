"""engine の自己テスト: 合成動画を作り、カット検出と無劣化切り出しのフレーム数を検証する。

    py -3 test_engine.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e  # noqa: E402

FF = e.find_executable('ffmpeg')
FP = e.find_executable('ffprobe')


def make_video(d: Path, ext: str, gop_args):
    out = d / f'src{ext}'
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-y',
                    '-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=24000/1001:duration=3',
                    '-f', 'lavfi', '-i', 'mandelbrot=size=640x360:rate=24000/1001',
                    '-f', 'lavfi', '-i', 'smptebars=size=640x360:rate=24000/1001:duration=1.5',
                    '-f', 'lavfi', '-i', 'color=c=0x334488:size=640x360:rate=24000/1001:duration=2.2',
                    '-f', 'lavfi', '-i', 'testsrc=size=640x360:rate=24000/1001:duration=2.7',
                    '-f', 'lavfi', '-i', 'sine=frequency=440:duration=11.6',
                    '-filter_complex',
                    '[1]trim=duration=2.2,setpts=PTS-STARTPTS[m];'
                    '[3]drawbox=x=40+t*100:y=120:w=120:h=120:color=yellow:t=fill[c];'
                    '[0][m][2][c][4]concat=n=5:v=1:a=0[v]',
                    '-map', '[v]', '-map', '5', '-c:v', 'libx264', *gop_args, '-c:a', 'aac', str(out)],
                   check=True)
    return out


def nframes(p):
    r = subprocess.run([FP, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'frame=pts_time',
                        '-of', 'csv=p=0', str(p)], capture_output=True, text=True)
    return len([x for x in r.stdout.split() if x.strip(', ')])


def check_images(src: Path, info, an, kf, d: Path) -> bool:
    """連番画像出力が、キーフレームでない位置からでもフレーム単位でぴったりか（先頭から全デコードした結果と画素比較）"""
    import numpy as np
    W, H = info.width, info.height
    cm = ':in_color_matrix=bt709' if not info.color_space and info.height >= 720 else ''
    vf = f'scale=flags=accurate_rnd+full_chroma_int+bicubic{cm},format=rgb24'
    raw = subprocess.run([FF, '-v', 'error', '-i', str(src), '-map', '0:v:0', '-vf', vf, '-fps_mode', 'passthrough',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'], capture_output=True).stdout
    ref = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    kfi = {min(range(len(an.times)), key=lambda i: abs(an.times[i] - k)) for k in kf}
    ok = True
    for f0 in [f for f in (1, 30, 47, 100, 130, 250) if f < len(ref) - 8 and f not in kfi][:3]:
        out = d / f'seq{f0}'
        out.mkdir()
        n = 6
        got = e.export_images(str(src), an.times[f0], n, str(out), 'x_', 'png', f0, FF, info)
        files = sorted(os.listdir(out))
        diff = 0
        for i, fn in enumerate(files):
            r = subprocess.run([FF, '-v', 'error', '-i', str(out / fn), '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
                               capture_output=True).stdout
            diff = max(diff, int(np.abs(np.frombuffer(r, np.uint8).reshape(H, W, 3).astype(int)
                                        - ref[f0 + i]).max()))
        good = got == n and len(files) == n and files[0] == f'x_{f0:06d}.png' and diff == 0
        print(f'   images from F{f0:3d}: {len(files)} files, first={files[0] if files else None}, maxdiff={diff}',
              'OK' if good else 'NG')
        ok &= good
    out = d / 'seqbmp'
    out.mkdir()
    e.export_images(str(src), an.times[1], 3, str(out), '', 'bmp', 1, FF, info)
    good = sorted(os.listdir(out)) == ['000001.bmp', '000002.bmp', '000003.bmp']
    print('   bmp', sorted(os.listdir(out)), 'OK' if good else 'NG')
    return ok and good


def main():
    ok = True
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for ext in ('.mkv', '.mp4'):
            for gop in (['-g', '48', '-sc_threshold', '0', '-bf', '2'], ['-bf', '3']):
                src = make_video(d, ext, gop)
                info = e.probe(str(src), FP)
                kf = e.keyframes(str(src), FP, info)
                an = e.analyze(str(src), FF, info)
                cuts = e.find_cuts(an, e.DetectParams())
                expect = [0, 72, 125, 161, 214]
                print(ext, gop, 'cuts', cuts, 'OK' if cuts == expect else 'NG')
                ok &= cuts == expect
                bounds = cuts + [len(an.times)]
                for a, b in zip(bounds, bounds[1:]):
                    end = an.times[b] if b < len(an.times) else info.duration
                    pl = e.plan_export(an.times[a], end, kf, info.fps, info.duration)
                    out = d / f'o{a}{ext}'
                    e.export_copy(str(src), pl, str(out), FF, info)
                    got, want = nframes(out), b - a + pl.lead_frames
                    print(f'   cut {a:3d}-{b:3d} lead={pl.lead_frames:2d} frames {got}/{want}',
                          'OK' if got == want else 'NG')
                    ok &= got == want
                sd = d / f'img{ext[1:]}{len(gop)}'
                sd.mkdir()
                ok &= check_images(src, info, an, kf, sd)
        # HD・10bit HEVC（色空間の指定なし → BT.709 扱い）
        hd = d / 'hd.mkv'
        subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i',
                        'testsrc2=size=1280x720:rate=24000/1001:duration=6', '-c:v', 'libx265', '-pix_fmt', 'yuv420p10le',
                        '-x265-params', 'log-level=error:keyint=48', str(hd)], check=True)
        info = e.probe(str(hd), FP)
        an = e.analyze(str(hd), FF, info)
        print('.mkv hevc10 1280x720')
        sd = d / 'imghd'
        sd.mkdir()
        ok &= check_images(hd, info, an, e.keyframes(str(hd), FP, info), sd)
    print('ALL OK' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
