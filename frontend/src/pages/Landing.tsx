import { Link } from "react-router-dom";
import { FileSearch, ShieldCheck, Quote, Layers, ArrowRight, Database } from "lucide-react";
import { Logo } from "../components/Logo";

const FEATURES = [
  { icon: FileSearch, title: "Semantic retrieval", body: "Upload PDFs, Markdown, DOCX and TXT documents. Every document is chunked and embedded for meaning-based search, not just keywords." },
  { icon: Quote, title: "Grounded answers with citations", body: "Answers are generated only from retrieved passages, and every answer lists the sources it drew from with the exact text you can inspect." },
  { icon: ShieldCheck, title: "Honest by design", body: "When your documents do not contain the answer, DocuMind says so instead of inventing one. Untrusted document text never runs as instructions." },
];

const STEPS = [
  { n: 1, title: "Upload", body: "Drop documents into a private workspace. They are parsed, chunked with source metadata preserved, and embedded." },
  { n: 2, title: "Ask", body: "Type a question in chat. The system retrieves the most relevant passages for your own documents only." },
  { n: 3, title: "Verify", body: "Read the answer with its cited sources. Expand any source to see the exact page or section it came from." },
];

export default function Landing() {
  return (
    <div className="min-h-screen bg-white">
      <header className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
        <div className="flex items-center gap-2">
          <Logo to="/" size={32} />
        </div>
        <nav className="flex items-center gap-2 text-sm">
          <Link to="/login" className="rounded-lg px-3 py-2 font-medium text-ink-600 hover:bg-ink-100">Sign in</Link>
          <Link to="/register" className="rounded-lg bg-brand-600 px-4 py-2 font-medium text-white hover:bg-brand-700">Get started</Link>
        </nav>
      </header>

      <section className="mx-auto max-w-6xl px-6 pb-16 pt-12 md:pt-20">
        <div className="mx-auto max-w-3xl text-center">
          <span className="inline-flex items-center rounded-full border border-brand-100 bg-brand-50 px-3 py-1 text-xs font-medium text-brand-700">
            Retrieval-Augmented Generation platform
          </span>
          <h1 className="mt-5 text-4xl font-semibold tracking-tight md:text-5xl">
            Ask your documents anything — get answers you can <span className="text-brand-600">verify</span>
          </h1>
          <p className="mt-4 text-lg text-ink-500">
            DocuMind AI indexes your documents and answers questions with grounded, cited responses. If the answer is not in your documents, it says so.
          </p>
          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <Link to="/register" className="inline-flex items-center gap-2 rounded-lg bg-brand-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-brand-700">
              Get started <ArrowRight className="h-4 w-4" />
            </Link>
            <Link to="/login" className="inline-flex items-center rounded-lg border border-ink-200 px-5 py-2.5 text-sm font-medium text-ink-700 hover:bg-ink-50">
              Sign in
            </Link>
          </div>
        </div>

        <div className="mx-auto mt-14 max-w-4xl overflow-hidden rounded-2xl border border-ink-200 bg-ink-50 shadow-card">
          <div className="flex gap-1.5 border-b border-ink-200 bg-white px-4 py-3">
            <span className="h-3 w-3 rounded-full bg-ink-200" /><span className="h-3 w-3 rounded-full bg-ink-200" /><span className="h-3 w-3 rounded-full bg-ink-200" />
          </div>
          <div className="grid gap-4 p-6 md:grid-cols-5">
            <div className="space-y-3 md:col-span-2">
              <div className="rounded-xl border border-ink-200 bg-white p-4">
                <p className="text-xs font-medium uppercase tracking-wide text-ink-400">Chat</p>
                <p className="mt-2 text-sm font-medium">What was the Q3 budget?</p>
              </div>
              <div className="rounded-xl border border-brand-200 bg-brand-50 p-4">
                <p className="text-xs font-medium uppercase tracking-wide text-brand-500">Answer</p>
                <p className="mt-2 text-sm">The Q3 budget was €1.2M. <span className="ml-1 rounded bg-white px-1.5 py-0.5 text-xs font-medium text-brand-700">src 1</span></p>
              </div>
            </div>
            <div className="rounded-xl border border-ink-200 bg-white p-4 md:col-span-3">
              <p className="text-xs font-medium uppercase tracking-wide text-ink-400">Retrieved sources</p>
              <div className="mt-3 space-y-2">
                <div className="rounded-lg bg-ink-50 p-3 text-sm text-ink-600">finance-report.pdf <span className="text-ink-400">· page 4</span><div className="mt-1 line-clamp-2 text-xs">…the total Q3 operating budget was €1.2 million, allocated across three teams…</div></div>
                <div className="rounded-lg bg-ink-50 p-3 text-sm text-ink-600">finance-report.pdf <span className="text-ink-400">· page 7</span><div className="mt-1 line-clamp-2 text-xs">…mid-year review adjusted the Q3 allocation by 4%…</div></div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="border-y border-ink-100 bg-ink-50/60 py-16">
        <div className="mx-auto grid max-w-6xl gap-8 px-6 md:grid-cols-3">
          {FEATURES.map(({ icon: Icon, title, body }) => (
            <div key={title}>
              <div className="mb-3 grid h-10 w-10 place-items-center rounded-lg bg-white shadow-card"><Icon className="h-5 w-5 text-brand-600" /></div>
              <h3 className="font-semibold">{title}</h3>
              <p className="mt-2 text-sm leading-6 text-ink-500">{body}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-6 py-16">
        <h2 className="mb-10 text-center text-2xl font-semibold tracking-tight">How the RAG workflow works</h2>
        <div className="grid gap-8 md:grid-cols-3">
          {STEPS.map(({ n, title, body }) => (
            <div key={n} className="relative rounded-xl border border-ink-200 bg-white p-6 shadow-card">
              <span className="absolute -top-3 left-6 grid h-7 w-7 place-items-center rounded-full bg-brand-600 text-xs font-bold text-white">{n}</span>
              <h3 className="font-semibold">{title}</h3>
              <p className="mt-2 text-sm leading-6 text-ink-500">{body}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="border-t border-ink-100 bg-ink-900 py-16 text-white">
        <div className="mx-auto grid max-w-6xl items-center gap-10 px-6 md:grid-cols-2">
          <div>
            <h2 className="flex items-center gap-2 text-2xl font-semibold tracking-tight"><ShieldCheck className="h-6 w-6 text-emerald-400" /> Privacy &amp; security</h2>
            <ul className="mt-4 space-y-3 text-sm text-ink-300">
              <li className="flex gap-2"><Database className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" /> Your documents remain in your private workspace, isolated per user at the database level.</li>
              <li className="flex gap-2"><Layers className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" /> Retrieval is scoped to your own documents — no cross-user access, enforced in every query.</li>
              <li className="flex gap-2"><ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" /> Delete a document and its indexed data is removed with it.</li>
            </ul>
          </div>
          <div className="rounded-xl border border-ink-700 bg-ink-800 p-6">
            <h3 className="font-semibold">Example use cases</h3>
            <ul className="mt-3 space-y-2 text-sm text-ink-300">
              <li>· Ask a PDF annual report specific financial questions</li>
              <li>· Find decisions, dates and requirements across a policy folder</li>
              <li>· Summarise a long technical document in your own words</li>
              <li>· Compare what two documents say about the same topic</li>
            </ul>
          </div>
        </div>
      </section>

      <footer className="border-t border-ink-100 py-8 text-center text-sm text-ink-400">
        DocuMind AI — a portfolio RAG project. No fabricated claims: evaluation metrics are generated by real runs.
      </footer>
    </div>
  );
}
