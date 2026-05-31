import {
  CheckCircle2,
  FileText,
  Loader2,
  RefreshCw,
  Trash2,
  Upload,
  XCircle,
} from "lucide-react";
import { useRef } from "react";

import type { Paper } from "../types";

interface PaperListProps {
  papers: Paper[];
  selectedPaperId: string | null;
  isUploading: boolean;
  onUpload: (file: File) => void;
  onDelete: (paperId: string) => void;
  onSelect: (paperId: string) => void;
  onRefresh: () => void;
}

export function PaperList({
  papers,
  selectedPaperId,
  isUploading,
  onUpload,
  onDelete,
  onSelect,
  onRefresh,
}: PaperListProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  return (
    <section className="panel-block paper-block" aria-label="论文库">
      <div className="block-header">
        <h2>论文库</h2>
        <div className="header-actions">
          <button className="icon-button" type="button" onClick={onRefresh} title="刷新论文">
            <RefreshCw size={16} />
          </button>
          <button
            className="icon-button primary"
            type="button"
            disabled={isUploading}
            onClick={() => fileInputRef.current?.click()}
            title="上传 PDF"
          >
            <Upload size={16} />
          </button>
        </div>
      </div>
      <input
        ref={fileInputRef}
        className="hidden-file"
        type="file"
        accept="application/pdf,.pdf"
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file) {
            onUpload(file);
          }
          event.currentTarget.value = "";
        }}
      />
      <div className="scroll-list">
        {papers.length === 0 ? (
          <div className="empty-compact">还没有上传论文</div>
        ) : (
          papers.map((paper) => (
            <div
              className={`list-row paper-row ${
                paper.paper_id === selectedPaperId ? "selected" : ""
              }`}
              key={paper.paper_id}
            >
              <button
                className="row-main"
                type="button"
                onClick={() => onSelect(paper.paper_id)}
                title={paper.filename}
              >
                <FileText size={16} />
                <span>
                  <strong>{paper.filename}</strong>
                  <small>
                    {renderStatus(paper)} · {paper.size_kb ?? "-"} KB
                  </small>
                </span>
              </button>
              <StatusIcon status={paper.status} />
              <button
                className="icon-button danger"
                type="button"
                disabled={paper.status === "processing"}
                onClick={() => onDelete(paper.paper_id)}
                title="删除论文"
              >
                <Trash2 size={15} />
              </button>
            </div>
          ))
        )}
      </div>
    </section>
  );
}

function StatusIcon({ status }: { status: string }) {
  if (status === "ready") {
    return <CheckCircle2 className="status-icon ready" size={16} aria-label="ready" />;
  }
  if (status === "failed") {
    return <XCircle className="status-icon failed" size={16} aria-label="failed" />;
  }
  return <Loader2 className="status-icon processing spin" size={16} aria-label="processing" />;
}

function renderStatus(paper: Paper): string {
  if (paper.status === "ready") {
    return "可检索";
  }
  if (paper.status === "failed") {
    return paper.fail_reason ? `失败：${paper.fail_reason}` : "索引失败";
  }
  return "索引中";
}
