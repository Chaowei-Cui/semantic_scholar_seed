"""
PDF 下载脚本
从 JSONL 文件中读取论文数据，根据 openAccessPdf 中的 URL 下载 PDF
文件以 paperId 命名
"""

import json
import os
import time
import requests
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed


def load_papers_from_jsonl(jsonl_path: str) -> list[dict]:
    """从 JSONL 文件加载论文数据"""
    papers = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                papers.append(json.loads(line))
    return papers


def get_pdf_url(paper: dict) -> Optional[str]:
    """从论文数据中提取 PDF URL"""
    open_access_pdf = paper.get('openAccessPdf')
    if open_access_pdf and isinstance(open_access_pdf, dict):
        return open_access_pdf.get('url')
    return None


def download_pdf(url: str, save_path: str, timeout: int = 60) -> bool:
    """
    下载 PDF 文件
    
    Args:
        url: PDF 下载链接
        save_path: 保存路径
        timeout: 超时时间（秒）
    
    Returns:
        是否下载成功
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'application/pdf,*/*',
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=timeout, stream=True)
        response.raise_for_status()
        
        # 检查内容类型是否为 PDF
        content_type = response.headers.get('Content-Type', '')
        if 'pdf' not in content_type.lower() and not url.endswith('.pdf'):
            print(f"  [WARN] Content-Type may not be PDF: {content_type}")
        
        # 保存文件
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        
        return True
        
    except requests.exceptions.Timeout:
        print(f"  [ERR] Timeout: {url}")
        return False
    except requests.exceptions.HTTPError as e:
        print(f"  [ERR] HTTP Error {e.response.status_code}: {url}")
        return False
    except requests.exceptions.RequestException as e:
        print(f"  [ERR] Request Error: {e}")
        return False


def download_paper(paper: dict, output_dir: str) -> tuple[str, bool, str]:
    """
    下载单篇论文的 PDF
    
    Returns:
        (paper_id, success, message)
    """
    paper_id = paper.get('paperId', 'unknown')
    title = paper.get('title', 'No title')[:50]
    
    pdf_url = get_pdf_url(paper)
    if not pdf_url:
        return (paper_id, False, "No PDF link")
    
    save_path = os.path.join(output_dir, f"{paper_id}.pdf")
    
    # 检查是否已存在
    if os.path.exists(save_path):
        return (paper_id, True, "Already exists, skip")
    
    # 下载
    success = download_pdf(pdf_url, save_path)
    
    if success:
        return (paper_id, True, "Downloaded")
    else:
        return (paper_id, False, "Download failed")


def batch_download(jsonl_path: str, output_dir: str, max_workers: int = 5):
    """
    批量多线程下载 PDF
    
    Args:
        jsonl_path: JSONL 文件路径
        output_dir: 输出目录
        max_workers: 最大并发线程数
    """
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 加载论文数据
    print(f"[INFO] Loading data: {jsonl_path}")
    papers = load_papers_from_jsonl(jsonl_path)
    print(f"       Total {len(papers)} papers")
    
    # 过滤有 PDF 链接的论文
    papers_with_pdf = [p for p in papers if get_pdf_url(p)]
    print(f"       {len(papers_with_pdf)} papers have open access PDF links")
    
    # 统计
    success_count = 0
    skip_count = 0
    fail_count = 0
    completed = 0
    total = len(papers_with_pdf)
    
    print(f"\n[DOWNLOAD] Saving to: {output_dir}")
    print(f"[INFO] Using {max_workers} threads")
    print("-" * 60)
    
    # 使用线程池进行多线程下载
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有下载任务
        future_to_paper = {
            executor.submit(download_paper, paper, output_dir): paper
            for paper in papers_with_pdf
        }
        
        # 处理完成的任务
        for future in as_completed(future_to_paper):
            paper = future_to_paper[future]
            paper_id = paper.get('paperId', 'unknown')
            title = paper.get('title', 'No title')
            
            # 截断标题用于显示，并移除可能导致编码问题的特殊字符
            display_title = title[:40] + "..." if len(title) > 40 else title
            display_title = display_title.encode('ascii', 'replace').decode('ascii')
            
            completed += 1
            
            try:
                result_id, success, message = future.result()
                
                if success:
                    if "skip" in message.lower() or "exist" in message.lower():
                        skip_count += 1
                        print(f"[{completed}/{total}] {paper_id[:12]}... | [SKIP] {message}")
                    else:
                        success_count += 1
                        print(f"[{completed}/{total}] {paper_id[:12]}... | [OK] {message}")
                else:
                    fail_count += 1
                    print(f"[{completed}/{total}] {paper_id[:12]}... | [FAIL] {message}")
                    
            except Exception as e:
                fail_count += 1
                print(f"[{completed}/{total}] {paper_id[:12]}... | [ERR] {str(e)[:50]}")
    
    # 总结
    print("-" * 60)
    print(f"\n[SUMMARY]")
    print(f"   Success: {success_count}")
    print(f"   Skipped: {skip_count}")
    print(f"   Failed:  {fail_count}")
    print(f"   Output:  {output_dir}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='从 JSONL 下载开放获取 PDF')
    parser.add_argument('--input', '-i', type=str, 
                        default='/data/home/intern001/cuichaowei/semantic_search/results/REBCO_pinning.jsonl',
                        help='输入的 JSONL 文件路径')
    parser.add_argument('--output', '-o', type=str,
                        default='/data/home/intern001/cuichaowei/semantic_search/pdf',
                        help='PDF 保存目录')
    parser.add_argument('--workers', '-w', type=int,
                        default=10,
                        help='并发下载线程数 (默认: 5)')
    
    args = parser.parse_args()
    
    # 获取脚本所在目录
    script_dir = Path(__file__).parent
    
    # 处理相对路径
    input_path = args.input
    if not os.path.isabs(input_path):
        input_path = script_dir / input_path
    
    output_path = args.output
    if not os.path.isabs(output_path):
        output_path = script_dir / output_path
    
    batch_download(str(input_path), str(output_path), max_workers=args.workers)


if __name__ == '__main__':
    main()
