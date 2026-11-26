interface HeaderProps {
  online: boolean | null;
}

function Header({ online }: HeaderProps) {
  const label = online === null ? "Connecting" : online ? "All systems online" : "Backend offline";
  const state = online === null ? "pending" : online ? "on" : "off";

  return (
    <header className="header">
      <div className="container header-inner">
        <a className="brand" href="#top" aria-label="DeepShield home">
          <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
            <defs>
              <linearGradient id="brand-grad" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stopColor="#22d3ee" />
                <stop offset="1" stopColor="#a78bfa" />
              </linearGradient>
            </defs>
            <path fill="url(#brand-grad)" d="M16 2 4 7v8c0 7.4 5.1 13.6 12 15 6.9-1.4 12-7.6 12-15V7L16 2Z" />
            <path className="brand-check" d="m11 16 3.5 3.5L21.5 12" />
          </svg>
          <span>Deep<b>Shield</b></span>
        </a>
        <nav className="nav">
          <a href="#analyze">Analyze</a>
          <a href="#models">Models</a>
          <a href="#pipeline">Pipeline</a>
        </nav>
        <span className={`status status-${state}`}>
          <span className="status-dot" />
          {label}
        </span>
      </div>
    </header>
  );
}

export default Header;
