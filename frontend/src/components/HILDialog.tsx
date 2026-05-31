import { Check, X } from "lucide-react";

import type { HILRequest } from "../types";

interface HILDialogProps {
  request: HILRequest | null;
  onConfirm: () => void;
  onCancel: () => void;
}

export function HILDialog({ request, onConfirm, onCancel }: HILDialogProps) {
  if (!request) {
    return null;
  }

  return (
    <div className="modal-backdrop" role="presentation">
      <section className="hil-dialog" role="dialog" aria-modal="true" aria-label="需要确认">
        <div>
          <h2>需要确认</h2>
          <p className="dialog-tool">{request.toolName}</p>
        </div>
        <p>{request.description}</p>
        <div className="dialog-actions">
          <button className="text-button" type="button" onClick={onCancel}>
            <X size={16} />
            取消
          </button>
          <button className="text-button primary" type="button" onClick={onConfirm}>
            <Check size={16} />
            确认
          </button>
        </div>
      </section>
    </div>
  );
}
