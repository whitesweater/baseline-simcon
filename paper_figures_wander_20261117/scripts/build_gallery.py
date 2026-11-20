"""Build a local, relative-link gallery from the figures already on disk."""

import argparse
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import quote


FEATURED_NAMES = [
    "convergence_distance_panel.png",
    "convergence_similarity_panel.png",
    "latent_sweep_codi_group.png",
    "llama1b_latent_sweep_gsm_hard.png",
]
TITLES = {
    "convergence_distance_panel.png": "收敛距离",
    "convergence_similarity_panel.png": "收敛相似度",
    "latent_sweep_codi_group.png": "CODI 系列 latent token sweep",
    "llama1b_latent_sweep_gsm_hard.png": "Llama1B · GSM-Hard latent token sweep",
}


def build_gallery(root):
    figures = root / "figures"
    images = sorted(figures.rglob("*.png")) if figures.exists() else []
    tables = sorted(figures.rglob("*.csv")) if figures.exists() else []
    featured = [path for name in FEATURED_NAMES for path in images if path.name == name]
    featured_set = set(featured)
    remaining = [path for path in images if path not in featured_set]

    def relative(path):
        return path.relative_to(root).as_posix()

    def card(path, eager=False):
        rel = relative(path)
        url = quote(rel, safe="/")
        title = TITLES.get(
            path.name,
            path.stem.replace("_", " ")
            .replace("sircl", "wander")
            .replace("SIRCL", "wander"),
        )
        loading = "eager" if eager else "lazy"
        return f"""<figure>
  <a class="image-link" href="{url}" aria-label="打开原图：{escape(title, quote=True)}"><img src="{url}" alt="{escape(title, quote=True)}" loading="{loading}"></a>
  <figcaption><strong>{escape(title)}</strong><a class="file" href="{url}">{escape(rel)}</a></figcaption>
</figure>"""

    featured_html = "\n".join(card(path, True) for path in featured)
    remaining_html = "\n".join(card(path) for path in remaining)
    table_html = "\n".join(
        f'<li><a href="{quote(relative(path), safe="/")}">{escape(relative(path))}</a></li>'
        for path in tables
    )
    empty = '<p class="empty">当前尚未发现图片。绘图结束后，重跑索引脚本即可刷新。</p>'
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>wander · 论文图表索引</title>
<style>
:root{{color-scheme:light;--ink:#172735;--muted:#5a6b77;--line:#dce3e8;--accent:#116d76}}
*{{box-sizing:border-box}}body{{margin:0;background:#f5f7f8;color:var(--ink);font:15px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1480px;margin:auto;padding:48px 28px 64px}}header{{max-width:950px;margin-bottom:36px}}.eyebrow{{font-size:12px;letter-spacing:.12em;color:var(--accent);font-weight:700}}h1{{font-size:clamp(28px,4vw,42px);line-height:1.2;margin:10px 0 20px}}h2{{font-size:22px;margin:0 0 18px}}p{{margin:12px 0}}.note,.meta{{color:var(--muted)}}.meta{{font-size:12px}}nav{{display:flex;flex-wrap:wrap;gap:12px 24px;margin-top:22px}}a{{color:var(--accent);text-decoration:none}}a:hover{{text-decoration:underline}}a:focus-visible{{outline:3px solid #72bdc4;outline-offset:4px}}section{{margin-top:40px;scroll-margin-top:20px}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}}figure{{margin:0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff;min-width:0}}.image-link{{display:flex;align-items:center;justify-content:center;background:#fff;min-height:180px}}img{{display:block;width:100%;height:auto}}figcaption{{border-top:1px solid var(--line);padding:15px 18px}}figcaption strong{{display:block;font-size:14px}}.file{{display:block;font:11px/1.6 ui-monospace,monospace;margin-top:6px;overflow-wrap:anywhere}}ul{{padding-left:22px}}li{{margin:8px 0;overflow-wrap:anywhere}}.empty{{border:1px dashed var(--line);padding:24px;background:#fff;color:var(--muted)}}footer{{border-top:1px solid var(--line);padding-top:20px;margin-top:42px;color:var(--muted);font-size:12px}}
@media(max-width:760px){{main{{padding:28px 14px 40px}}.grid{{grid-template-columns:1fr;gap:16px}}header{{margin-bottom:26px}}section{{margin-top:30px}}figcaption{{padding:12px 14px}}}}
</style>
</head>
<body><main>
<header><div class="eyebrow">论文图表 · 本地重绘副本</div><h1>wander 图表索引</h1>
<p>方法显示名统一为小写 <strong>wander</strong>。图片基于已有数据与原绘图脚本重绘，点击可打开完整原图。</p>
<p class="note">GSM-Hard 等多数据集 sweep 沿用原脚本固定表；此处不表示重新运行或核验了实验。内部 <code>sircl</code> / <code>codi_sircl</code> 数据键保留，详见复现说明。</p>
<p class="meta">本次索引实际收录 {len(images)} 张 PNG、{len(tables)} 个 CSV · 生成于 {timestamp}</p>
<nav aria-label="图表索引"><a href="#featured">重点图</a><a href="#all-figures">其余图片</a><a href="#tables">数据表</a><a href="README.md">说明与复现</a></nav></header>
<section id="featured"><h2>重点图</h2>{f'<div class="grid">{featured_html}</div>' if featured else empty}</section>
<section id="all-figures"><h2>其余图片</h2>{f'<div class="grid">{remaining_html}</div>' if remaining else '<p class="note">没有其他已生成 PNG。</p>'}</section>
<section id="tables"><h2>随图数据表</h2>{f'<ul>{table_html}</ul>' if tables else '<p class="note">当前未发现随图 CSV。</p>'}</section>
<footer>所有图片和文件链接均为相对路径；完整保留此目录即可离线浏览。索引只列出磁盘中实际存在的文件。</footer>
</main></body></html>
"""
    output = root / "index.html"
    output.write_text(document, encoding="utf-8")
    print(f"Gallery: {output}\nPNG: {len(images)}\nCSV: {len(tables)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Gallery root; index.html is written here.",
    )
    build_gallery(parser.parse_args().root.resolve())
