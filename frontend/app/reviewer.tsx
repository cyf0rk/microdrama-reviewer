"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type Issue = { timecode: string; time: number; category: string; description: string; severity: "critical" | "minor" };
type Review = { id: string; status: "queued" | "running" | "done" | "failed"; duration: number; issues: Issue[]; error: string | null };

const MAX_BYTES = 500 * 1024 * 1024;
const EXTENSIONS = [".mp4", ".mov", ".webm", ".m4v"];
const POLL_MS = 2000;
const MAX_POLL_FAILURES = 5;

const label = (category: string) => category.replace(/_/g, " ");

function clock(totalSeconds: number) {
  const s = Math.floor(totalSeconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function currentId() {
  return new URLSearchParams(window.location.search).get("id");
}

function errorText(status: number, body: string): string {
  try {
    const detail = JSON.parse(body).detail;
    if (typeof detail === "string") return detail;
  } catch {}
  if (status === 413) return "That file is too large. The limit is 500 MB.";
  return "The upload failed. Please try again.";
}

const CODE_KEY = "access-code";

export default function Reviewer() {
  const [code, setCode] = useState("");
  const [id, setId] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const [review, setReview] = useState<Review | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [dragging, setDragging] = useState(false);
  const xhr = useRef<XMLHttpRequest | null>(null);

  useEffect(() => {
    const sync = () => {
      setId(currentId());
      setReview(null);
      setProblem(null);
    };
    sync();
    setCode(localStorage.getItem(CODE_KEY) ?? "");
    setReady(true);
    window.addEventListener("popstate", sync);
    return () => window.removeEventListener("popstate", sync);
  }, []);

  useEffect(() => {
    if (!id) return;
    let stopped = false;
    let failures = 0;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      let next: Review | null = null;
      try {
        const res = await fetch(`/api/reviews/${id}`, { cache: "no-store" });
        if (res.status === 404 || res.status === 422) {
          if (!stopped) setProblem("This review was not found. It may have been removed.");
          return;
        }
        if (!res.ok) throw new Error(String(res.status));
        next = await res.json();
        failures = 0;
      } catch {
        if (++failures >= MAX_POLL_FAILURES && !stopped) {
          setProblem("Could not reach the server. Please refresh to try again.");
          return;
        }
      }
      if (stopped) return;
      if (next) setReview(next);
      if (next && (next.status === "done" || next.status === "failed")) return;
      timer = setTimeout(tick, POLL_MS);
    };
    tick();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [id]);

  const upload = useCallback((file: File) => {
    setProblem(null);
    const name = file.name.toLowerCase();
    if (!EXTENSIONS.some((e) => name.endsWith(e))) {
      setProblem("Please choose an mp4, mov, webm or m4v video.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setProblem("That file is too large. The limit is 500 MB.");
      return;
    }
    const body = new FormData();
    body.append("file", file);
    const req = new XMLHttpRequest();
    xhr.current = req;
    req.open("POST", "/api/reviews");
    const saved = localStorage.getItem(CODE_KEY);
    if (saved) req.setRequestHeader("X-Access-Code", saved);
    req.upload.onprogress = (e) => {
      if (e.lengthComputable) setProgress(e.loaded / e.total);
    };
    req.onload = () => {
      xhr.current = null;
      setProgress(null);
      if (req.status === 202) {
        const newId = JSON.parse(req.responseText).id as string;
        window.history.pushState(null, "", `?id=${newId}`);
        setReview(null);
        setId(newId);
      } else {
        setProblem(errorText(req.status, req.responseText));
      }
    };
    req.onerror = () => {
      xhr.current = null;
      setProgress(null);
      setProblem("The upload failed. Check your connection and try again.");
    };
    setProgress(0);
    req.send(body);
  }, []);

  const cancelUpload = () => {
    xhr.current?.abort();
    xhr.current = null;
    setProgress(null);
  };

  const reset = () => {
    window.history.pushState(null, "", window.location.pathname);
    setId(null);
    setReview(null);
    setProblem(null);
  };

  if (!ready) return null;

  if (progress !== null) {
    return (
      <section className="card" aria-live="polite">
        <p>Uploading… {Math.round(progress * 100)}%</p>
        <progress value={progress} max={1} aria-label="Upload progress" />
        <button type="button" className="secondary" onClick={cancelUpload}>
          Cancel
        </button>
      </section>
    );
  }

  if (id && problem) {
    return (
      <section className="card" role="alert">
        <p>{problem}</p>
        <button type="button" onClick={reset}>
          Review another
        </button>
      </section>
    );
  }

  if (id && review?.status === "done") return <Result review={review} onReset={reset} />;

  if (id && review?.status === "failed") {
    return (
      <section className="card" role="alert">
        <p>{review.error ?? "The review failed. Please try again."}</p>
        <button type="button" onClick={reset}>
          Review another
        </button>
      </section>
    );
  }

  if (id) return <Waiting />;

  return (
    <section
      className={`card drop${dragging ? " over" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const file = e.dataTransfer.files[0];
        if (file) upload(file);
      }}
    >
      <p>Drop a video here to review it</p>
      <p className="hint">mp4, mov, webm or m4v, up to 500 MB and 10 minutes</p>
      <input
        type="password"
        className="code"
        placeholder="Access code"
        aria-label="Access code"
        value={code}
        onChange={(e) => {
          setCode(e.target.value);
          localStorage.setItem(CODE_KEY, e.target.value);
        }}
      />
      <label className="button">
        Choose a video
        <input
          type="file"
          accept=".mp4,.mov,.webm,.m4v,video/*"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) upload(file);
          }}
        />
      </label>
      {problem && (
        <p className="error" role="alert">
          {problem}
        </p>
      )}
    </section>
  );
}

function Waiting() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const start = Date.now();
    const t = setInterval(() => setSeconds((Date.now() - start) / 1000), 1000);
    return () => clearInterval(t);
  }, []);
  return (
    <section className="card" role="status">
      <p>Reviewing… {clock(seconds)}</p>
      <p className="hint">This can take several minutes. You can refresh this page and come back.</p>
    </section>
  );
}

function Result({ review, onReset }: { review: Review; onReset: () => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const [now, setNow] = useState(0);

  let active = -1;
  review.issues.forEach((issue, i) => {
    if (active < 0 || Math.abs(issue.time - now) < Math.abs(review.issues[active].time - now)) active = i;
  });

  const seek = (t: number) => {
    if (video.current) video.current.currentTime = t;
    setNow(t);
  };

  return (
    <div className="result">
      <div className="player">
        <video
          ref={video}
          src={`/api/reviews/${review.id}/video`}
          controls
          playsInline
          preload="metadata"
          onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)}
          onSeeked={(e) => setNow(e.currentTarget.currentTime)}
        />
      </div>
      <div className="notes">
        <div className="notes-head">
          <h2>
            {review.issues.length === 0
              ? "Notes"
              : `${review.issues.length} note${review.issues.length === 1 ? "" : "s"}`}
          </h2>
          <button type="button" className="secondary" onClick={onReset}>
            Review another
          </button>
        </div>
        {review.issues.length === 0 ? (
          <p>No notes for this episode.</p>
        ) : (
          <ol>
            {review.issues.map((issue, i) => (
              <li key={i}>
                <button
                  type="button"
                  className={`note${i === active ? " active" : ""}`}
                  aria-current={i === active ? "true" : undefined}
                  onClick={() => seek(issue.time)}
                >
                  <span className="meta">
                    <span className="time">{issue.timecode}</span>
                    <span>{label(issue.category)}</span>
                    <span className={`sev ${issue.severity}`}>{issue.severity}</span>
                  </span>
                  <span className="text">{issue.description}</span>
                </button>
              </li>
            ))}
          </ol>
        )}
      </div>
    </div>
  );
}
