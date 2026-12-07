import { Link } from "react-router-dom";

export default function NotFound() {
  return (
    <div className="page">
      <div className="container">
        <div className="notfound">
          <p className="eyebrow">404 · No such page</p>
          <h1>This shelf is empty.</h1>
          <p>
            The page you asked for does not exist. The catalogue, the analyser and a few hundred
            book specimens are still here.
          </p>
          <div className="hero-actions">
            <Link to="/" className="button button-primary">
              Back home
            </Link>
            <Link to="/library" className="button button-ghost">
              Browse the catalogue
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
