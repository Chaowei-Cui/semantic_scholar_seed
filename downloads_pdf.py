"""
PDF 下载脚本
从 JSONL 文件中读取论文数据，下载 ArXiv 论文的 PDF
使用 https://arxiv.org/pdf/{arxiv_id}.pdf 格式下载
"""

import json
import os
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


def get_arxiv_id(paper: dict) -> Optional[str]:
    """从论文数据中提取 ArXiv ID"""
    external_ids = paper.get('externalIds', {})
    return external_ids.get('ArXiv')


def is_valid_pdf(file_path: str) -> bool:
    """
    验证文件是否是有效的 PDF
    PDF 文件应以 %PDF- 开头
    """
    try:
        with open(file_path, 'rb') as f:
            header = f.read(8)
            return header.startswith(b'%PDF-')
    except Exception:
        return False


def download_pdf(arxiv_id: str, save_path: str, timeout: int = 60) -> bool:
    """
    从 ArXiv 下载 PDF
    
    Args:
        arxiv_id: ArXiv ID
        save_path: 保存路径
        timeout: 超时时间（秒）
    
    Returns:
        是否下载成功
    """
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    
    session = requests.Session()
    
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/121.0.0.0 Safari/537.36"
        ),
        "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
    }

    try:
        with session.get(
            url,
            headers=headers,
            stream=True,
            allow_redirects=True,
            timeout=timeout
        ) as r:
            r.raise_for_status()

            with open(save_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

        # 验证是否为有效 PDF
        if is_valid_pdf(save_path):
            return True
        else:
            # 删除无效文件
            if os.path.exists(save_path):
                os.remove(save_path)
            return False
        
    except Exception:
        # 清理可能的部分下载文件
        if os.path.exists(save_path):
            os.remove(save_path)
        return False


def download_paper(paper: dict, output_dir: str) -> tuple[str, bool, str]:
    """
    下载单篇论文的 PDF
    
    Returns:
        (paper_id, success, message)
    """
    paper_id = paper.get('paperId', 'unknown')
    arxiv_id = get_arxiv_id(paper)
    
    if not arxiv_id:
        return (paper_id, False, "No ArXiv ID")
    
    save_path = os.path.join(output_dir, f"{paper_id}.pdf")
    
    # 检查是否已存在且有效
    if os.path.exists(save_path):
        if is_valid_pdf(save_path):
            return (paper_id, True, "Already exists, skip")
        else:
            # 删除无效文件，重新下载
            os.remove(save_path)
    
    # 下载
    success = download_pdf(arxiv_id, save_path)
    
    if success:
        return (paper_id, True, f"Downloaded (arXiv:{arxiv_id})")
    else:
        return (paper_id, False, f"Download failed (arXiv:{arxiv_id})")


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
    
    # 过滤有 ArXiv ID 的论文
    papers_with_arxiv = [p for p in papers if get_arxiv_id(p)]
    print(f"       {len(papers_with_arxiv)} papers have ArXiv ID")
    
    # 统计
    success_count = 0
    skip_count = 0
    fail_count = 0
    completed = 0
    total = len(papers_with_arxiv)
    
    print(f"\n[DOWNLOAD] Saving to: {output_dir}")
    print(f"[INFO] Using {max_workers} threads")
    print(f"[INFO] Download URL format: https://arxiv.org/pdf/{{arxiv_id}}.pdf")
    print("-" * 60)
    
    # 使用线程池进行多线程下载
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有下载任务
        future_to_paper = {
            executor.submit(download_paper, paper, output_dir): paper
            for paper in papers_with_arxiv
        }
        
        # 处理完成的任务
        for future in as_completed(future_to_paper):
            paper = future_to_paper[future]
            paper_id = paper.get('paperId', 'unknown')
            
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


def clean_invalid_pdfs(pdf_dir: str, delete: bool = False) -> list[str]:
    """
    扫描并清理无效的 PDF 文件
    
    Args:
        pdf_dir: PDF 目录
        delete: 是否删除无效文件（False 时只报告）
    
    Returns:
        无效文件列表
    """
    invalid_files = []
    pdf_path = Path(pdf_dir)
    
    if not pdf_path.exists():
        print(f"[ERR] 目录不存在: {pdf_dir}")
        return invalid_files
    
    pdf_files = list(pdf_path.glob("*.pdf"))
    print(f"[INFO] 扫描 {len(pdf_files)} 个 PDF 文件...")
    
    for pdf_file in pdf_files:
        if not is_valid_pdf(str(pdf_file)):
            invalid_files.append(str(pdf_file))
            
            # 读取文件头来诊断问题
            try:
                with open(pdf_file, 'rb') as f:
                    header = f.read(100)
                header_preview = header[:50].decode('utf-8', errors='replace')
            except Exception:
                header_preview = "(无法读取)"
            
            print(f"  [无效] {pdf_file.name}")
            print(f"         文件头: {header_preview[:40]}...")
            
            if delete:
                os.remove(pdf_file)
                print(f"         -> 已删除")
    
    print(f"\n[结果] 共发现 {len(invalid_files)} 个无效文件")
    if invalid_files and not delete:
        print("       使用 --delete 参数删除这些文件")
    
    return invalid_files


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='从 JSONL 下载 ArXiv PDF')
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 下载命令
    download_parser = subparsers.add_parser('download', help='下载 PDF')
    download_parser.add_argument('--input', '-i', type=str, 
                        default='/data/home/intern001/cuichaowei/semantic_search/results/REBCO_pinning.jsonl',
                        help='输入的 JSONL 文件路径')
    download_parser.add_argument('--output', '-o', type=str,
                        default='/data/home/intern001/cuichaowei/semantic_search/pdf',
                        help='PDF 保存目录')
    download_parser.add_argument('--workers', '-w', type=int,
                        default=10,
                        help='并发下载线程数 (默认: 10)')
    
    # 清理命令
    clean_parser = subparsers.add_parser('clean', help='清理无效 PDF 文件')
    clean_parser.add_argument('--dir', '-d', type=str,
                        default=r'D:\Desktop\Github\semantic_search\pdf',
                        help='PDF 目录')
    clean_parser.add_argument('--delete', action='store_true',
                        help='删除无效文件（默认只报告）')
    
    args = parser.parse_args()
    
    # 默认执行下载
    if args.command is None or args.command == 'download':
        # 获取脚本所在目录
        script_dir = Path(__file__).parent
        
        # 处理参数（兼容无子命令调用）
        input_file = getattr(args, 'input', '/data/home/intern001/cuichaowei/semantic_search/results/REBCO_pinning.jsonl')
        output_dir = getattr(args, 'output', '/data/home/intern001/cuichaowei/semantic_search/pdf')
        workers = getattr(args, 'workers', 10)
        
        # 处理相对路径
        input_path = input_file
        if not os.path.isabs(input_path):
            input_path = script_dir / input_path
        
        output_path = output_dir
        if not os.path.isabs(output_path):
            output_path = script_dir / output_path
        
        batch_download(str(input_path), str(output_path), max_workers=workers)
    
    elif args.command == 'clean':
        clean_invalid_pdfs(args.dir, delete=args.delete)


if __name__ == '__main__':
    main()
