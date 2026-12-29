import Link from "next/link";
import { Button } from "@/components/ui/button";

const navigation = [
  { label: "Overview", href: "/" },
  { label: "Documents", href: "#" },
  { label: "Questions", href: "#" },
];

export function AppShell() {
  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
          <Link href="/" className="text-lg font-semibold tracking-tight text-ink">
            Evident
          </Link>
          <nav className="flex items-center gap-6 text-sm text-slate-600" aria-label="Main navigation">
            {navigation.map((item) => (
              <Link key={item.label} href={item.href} className="transition hover:text-ink">
                {item.label}
              </Link>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-12">
        <section className="rounded-xl border border-slate-200 bg-white p-8">
          <p className="mb-3 text-sm font-medium text-slate-500">Workspace overview</p>
          <h1 className="text-3xl font-semibold tracking-tight text-ink">
            Answers you can verify.
          </h1>
          <p className="mt-3 max-w-2xl text-slate-600">
            Evident is being initialized for evidence-grounded document search and
            citation-backed answers.
          </p>
          <div className="mt-5">
            <Button variant="outline" disabled>
              Document workspace
            </Button>
          </div>

          <div className="mt-8 grid gap-4 sm:grid-cols-3">
            {[
              ["Documents", "Not yet available"],
              ["Collections", "Not yet available"],
              ["Evidence runs", "Not yet available"],
            ].map(([title, status]) => (
              <article key={title} className="rounded-lg border border-slate-200 p-5">
                <h2 className="text-sm font-medium text-slate-500">{title}</h2>
                <p className="mt-2 text-sm text-ink">{status}</p>
              </article>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}
