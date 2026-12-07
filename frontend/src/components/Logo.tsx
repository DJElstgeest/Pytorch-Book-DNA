export default function Logo({ size = 34 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      role="img"
      aria-label="Book DNA logo"
      className="logo-mark"
    >
      <rect width="40" height="40" rx="9" fill="#1b1a17" />
      <path d="M11 9.5h7.5v21H11zM21.5 9.5H29v21h-7.5z" fill="#f4efe4" />
      <path d="M11 14.5h7.5M21.5 14.5H29M11 20h7.5M21.5 20H29M11 25.5h7.5M21.5 25.5H29" stroke="#b23a24" strokeWidth="1.6" />
      <circle cx="20" cy="14.5" r="1.4" fill="#c99a3f" />
      <circle cx="20" cy="20" r="1.4" fill="#c99a3f" />
      <circle cx="20" cy="25.5" r="1.4" fill="#c99a3f" />
    </svg>
  );
}
