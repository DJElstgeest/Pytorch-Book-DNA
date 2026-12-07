import { NavLink, Outlet } from "react-router-dom";
import Logo from "./Logo";

export default function Layout() {
  return (
    <div className="site">
      <header className="site-header">
        <div className="container header-inner">
          <NavLink to="/" className="brand" aria-label="Book DNA home">
            <Logo />
            <span className="brand-name">
              Book <em>DNA</em>
            </span>
          </NavLink>
          <nav className="site-nav" aria-label="Main navigation">
            <NavLink to="/library">Catalogue</NavLink>
            <NavLink to="/analyze">Analyse</NavLink>
          </nav>
        </div>
      </header>

      <main>
        <Outlet />
      </main>

      <footer className="site-footer">
        <div className="container footer-grid">
          <div className="footer-brand">
            <Logo size={30} />
            <div>
              <p className="footer-title">Book DNA</p>
              <p className="footer-note">
                A content-based discovery experiment. No LLM API, no collaborative filtering —
                just embeddings, a small PyTorch model and cosine similarity.
              </p>
            </div>
          </div>
          <div className="footer-col">
            <p className="footer-heading">Built with</p>
            <p>PyTorch · sentence-transformers</p>
            <p>FastAPI · React + TypeScript</p>
          </div>
          <div className="footer-col">
            <p className="footer-heading">Data</p>
            <p>CMU Book Summary Dataset</p>
            <p>Wikipedia text, CC BY-SA</p>
          </div>
        </div>
        <div className="container footer-bottom">
          <span>© {new Date().getFullYear()} Book DNA</span>
          <span className="footer-mono">cosine(meaning, dna)</span>
        </div>
      </footer>
    </div>
  );
}
