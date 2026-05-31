import { SendHorizontal } from "lucide-react";
import { FormEvent, useState } from "react";

import type { AskUserRequest } from "../types";

interface AskUserInputProps {
  request: AskUserRequest | null;
  onSubmit: (content: string) => void;
}

export function AskUserInput({ request, onSubmit }: AskUserInputProps) {
  const [value, setValue] = useState("");

  if (!request) {
    return null;
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = value.trim();
    if (!trimmed) {
      return;
    }
    onSubmit(trimmed);
    setValue("");
  }

  return (
    <form className="ask-user" onSubmit={handleSubmit}>
      <label htmlFor="ask-user-input">{request.question}</label>
      <div className="inline-input">
        <input
          id="ask-user-input"
          value={value}
          onChange={(event) => setValue(event.target.value)}
          placeholder="输入补充信息"
        />
        <button className="icon-button primary" type="submit" title="发送补充信息">
          <SendHorizontal size={16} />
        </button>
      </div>
    </form>
  );
}
