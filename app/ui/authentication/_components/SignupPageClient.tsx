// Account registration and workspace role requests.

"use client";

import Link from "next/link";
import { useState } from "react";
import { signUp, type UserRole } from "../../../infrastructure/auth";

/** Coach or analyst icon for the role cards. */
function RoleIcon({ role }: { role: UserRole }) {
  return role === "coach" ? (
    <svg viewBox="0 0 64 64" width="56" height="56" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <rect x="14" y="10" width="36" height="46" rx="5" />
      <path d="M24 10v-3h16v3" />
      <circle cx="25" cy="25" r="4" /><path d="M37 21l6 6M43 21l-6 6" />
      <path d="M27 29q6 12 14 10" strokeDasharray="3 3" /><path d="M38 36l3 3-4 2" />
      <path d="M22 47h20" />
    </svg>
  ) : (
    <svg viewBox="0 0 64 64" width="56" height="56" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M10 54h44" /><rect x="14" y="34" width="8" height="20" rx="2" /><rect x="28" y="24" width="8" height="30" rx="2" /><rect x="42" y="14" width="8" height="40" rx="2" />
      <path d="M12 26l12-8 10 6 18-14" /><path d="M46 10h6v6" />
    </svg>
  );
}

/** Sends the chosen role with the new account and explains the email verification step. */
export default function SignupPageClient() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<UserRole>("coach");
  const [showPassword, setShowPassword] = useState(false);
  const [message, setMessage] = useState("");
  const [success, setSuccess] = useState(false);
  const [loading, setLoading] = useState(false);

  async function handleSignup(e: React.FormEvent) {
    e.preventDefault();
    setMessage("");
    setSuccess(false);
    setLoading(true);

    try {
      await signUp(email, password, role);
      setMessage("Check your email to verify your account, then log in.");
      setSuccess(true);
    } catch (err: unknown) {
      setMessage(err instanceof Error ? err.message : "Sign-up failed.");
      setSuccess(false);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="auth-page">
      <div className="auth-shell">
        <div className="auth-stage">
          <div className="auth-badge">NBA Play Ranker • Account setup</div>

          <h1 className="auth-title">Join your team&apos;s bench.</h1>

          <p className="auth-copy">
            One account, built around your role on an NBA staff.
          </p>

          <svg className="auth-stage-court" viewBox="0 0 320 220" fill="none" aria-hidden="true">
            <g stroke="#47607c" strokeWidth="1.5">
              <path d="M10 10H310V210H10Z M110 10V110H210V10 M10 50C10 250 310 250 310 50" />
              <circle cx="160" cy="110" r="32" /><circle cx="160" cy="34" r="8" />
            </g>
            <path className="auth-stage-path" d="M60 170Q110 150 160 42" stroke="#b4a5ff" strokeWidth="3" strokeDasharray="7 7" />
            <circle cx="60" cy="170" r="12" fill="#b4a5ff" />
            <circle cx="250" cy="150" r="12" fill="#20334f" stroke="#b4a5ff" strokeWidth="2" />
          </svg>
        </div>

        <div className="auth-panel">
          <div className="auth-panel-kicker">Sign up</div>
          <h2 className="auth-panel-title">Create your account</h2>
          <p className="auth-panel-copy">
            Choose your role for your NBA team. Are you a coach or an analyst?
          </p>

          <form className="auth-form" onSubmit={handleSignup}>
            <div className="auth-field">
              <span className="auth-label">Your role</span>

              <div className="auth-role-grid">
                <button
                  type="button"
                  className={`auth-role-card ${role === "coach" ? "active" : ""}`}
                  onClick={() => setRole("coach")}
                  aria-pressed={role === "coach"}
                >
                  <RoleIcon role="coach" />
                  <div className="auth-role-title">Coach</div>
                </button>

                <button
                  type="button"
                  className={`auth-role-card ${role === "analyst" ? "active" : ""}`}
                  onClick={() => setRole("analyst")}
                  aria-pressed={role === "analyst"}
                >
                  <RoleIcon role="analyst" />
                  <div className="auth-role-title">Analyst</div>
                </button>
              </div>
            </div>

            <label className="auth-field">
              <span className="auth-label">Email</span>
              <input
                className="auth-input"
                type="email"
                placeholder="analyst@team.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                autoComplete="email"
                required
              />
            </label>

            <label className="auth-field">
              <span className="auth-label">Password</span>

              <div className="auth-input-wrap">
                <input
                  className="auth-input"
                  type={showPassword ? "text" : "password"}
                  placeholder="At least 8 characters"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  autoComplete="new-password"
                  minLength={8}
                  required
                />

                <button
                  type="button"
                  className="auth-toggle"
                  onClick={() => setShowPassword((v) => !v)}
                >
                  {showPassword ? "Hide" : "Show"}
                </button>
              </div>
            </label>

            <button type="submit" className="auth-submit" disabled={loading}>
              {loading ? "Creating account..." : "Create account"}
            </button>
          </form>

          {message ? (
            <div className={`auth-alert ${success ? "auth-alert-success" : "auth-alert-error"}`}>
              {message}
            </div>
          ) : null}

          <div className="auth-panel-note">
            Already have an account? <Link href="/login">Log in</Link>
          </div>
        </div>
      </div>
    </section>
  );
}
