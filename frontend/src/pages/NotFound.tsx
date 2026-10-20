import { Link } from "react-router-dom";
import { Logo } from "../components/Logo";

export default function NotFound() {
  return (
    <div className="grid min-h-screen place-items-center bg-white px-6">
      <div className="text-center">
        <div className="mx-auto max-w-max">
          <Logo size={40} />
        </div>
        <p className="mt-6 text-xs font-medium uppercase tracking-wide text-ink-400">Error 404</p>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight">Page not found</h1>
        <p className="mt-2 text-sm text-ink-500">The page you are looking for does not exist or has moved.</p>
        <Link
          to="/"
          className="mt-6 inline-flex items-center gap-2 rounded-lg bg-brand-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-brand-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-brand-500 focus-visible:ring-offset-2"
        >
          Back to the home page
        </Link>
      </div>
    </div>
  );
}
