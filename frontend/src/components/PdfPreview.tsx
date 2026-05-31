import { ChevronLeft, ChevronRight, FileSearch, RefreshCw, X } from "lucide-react";

import { previewUrl } from "../api/client";
import type { Paper } from "../types";

interface PdfPreviewProps {
  paper: Paper | null;
  page: number;
  onPageChange: (page: number) => void;
  onClose: () => void;
}

export function PdfPreview({ paper, page, onPageChange, onClose }: PdfPreviewProps) {
  return (
    <aside className="preview-panel" aria-label="PDF 预览">
      <div className="preview-toolbar">
        <div>
          <h2>PDF 预览</h2>
          <p>{paper?.filename ?? "选择一篇论文查看页面"}</p>
        </div>
        <div className="page-tools">
          <button
            className="icon-button"
            type="button"
            disabled={!paper || page <= 1}
            onClick={() => onPageChange(Math.max(1, page - 1))}
            title="上一页"
          >
            <ChevronLeft size={16} />
          </button>
          <input
            aria-label="页码"
            disabled={!paper}
            min={1}
            type="number"
            value={page}
            onChange={(event) =>
              onPageChange(Math.max(1, Number(event.target.value) || 1))
            }
          />
          <button
            className="icon-button"
            type="button"
            disabled={!paper}
            onClick={() => onPageChange(page + 1)}
            title="下一页"
          >
            <ChevronRight size={16} />
          </button>
          <button
            className="icon-button"
            type="button"
            disabled={!paper}
            onClick={() => onPageChange(page)}
            title="刷新预览"
          >
            <RefreshCw size={16} />
          </button>
          <button
            className="icon-button"
            type="button"
            onClick={onClose}
            title="关闭预览"
          >
            <X size={16} />
          </button>
        </div>
      </div>
      <div className="preview-body">
        {paper ? (
          <img
            key={`${paper.paper_id}-${page}`}
            alt={`${paper.filename} 第 ${page} 页`}
            src={previewUrl(paper.paper_id, page)}
          />
        ) : (
          <div className="empty-preview">
            <FileSearch size={34} />
            <span>还没有选中论文</span>
          </div>
        )}
      </div>
    </aside>
  );
}
