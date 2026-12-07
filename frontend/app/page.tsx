import { Suspense } from "react";
import Reviewer from "./reviewer";

export default function Page() {
  return (
    <main className="page">
      <h1>Episode reviewer</h1>
      <Suspense>
        <Reviewer />
      </Suspense>
    </main>
  );
}
