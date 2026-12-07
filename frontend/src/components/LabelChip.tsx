import type { LabelId } from "../types";

interface Props {
  id: LabelId | string;
  name: string;
  count?: number;
  active?: boolean;
  small?: boolean;
  onClick?: () => void;
}

export default function LabelChip({ id, name, count, active = false, small = false, onClick }: Props) {
  const className = [
    "chip",
    `label-${id}`,
    active ? "is-active" : "",
    small ? "chip-sm" : "",
    onClick ? "chip-button" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const content = (
    <>
      <span className="chip-dot" aria-hidden="true" />
      {name}
      {count !== undefined && <span className="chip-count">{count}</span>}
    </>
  );

  if (onClick) {
    return (
      <button type="button" className={className} onClick={onClick} aria-pressed={active}>
        {content}
      </button>
    );
  }
  return <span className={className}>{content}</span>;
}
