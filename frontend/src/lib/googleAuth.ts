declare global {
  interface Window {
    google?: any;
  }
}

let cachedRuntimeClientId: string | null = null;

/**
 * Returns the Google Web Client ID configured for the application.
 * Priority:
 * 1. Build/Dev time Vite environment variable: VITE_GOOGLE_CLIENT_ID
 * 2. Cached runtime client ID from backend configuration (/api/auth/config)
 * 3. Local storage fallback (for developer override/manual testing)
 */
export const getStoredGoogleClientId = (): string => {
  const envId = import.meta.env.VITE_GOOGLE_CLIENT_ID;
  if (typeof envId === "string" && envId.trim()) {
    return envId.trim();
  }
  if (typeof cachedRuntimeClientId === "string" && cachedRuntimeClientId.trim()) {
    return cachedRuntimeClientId.trim();
  }
  try {
    return localStorage.getItem("verifact_google_client_id") || "";
  } catch {
    return "";
  }
};

/**
 * Asynchronously resolves the Google Client ID.
 * If not present in import.meta.env, it queries the backend's /api/auth/config
 * so that deployed environments and different browsers get the shared configuration automatically.
 */
export const resolveGoogleClientId = async (): Promise<string> => {
  const current = getStoredGoogleClientId();
  if (current) return current;

  try {
    const res = await fetch("/api/auth/config");
    if (res.ok) {
      const data = await res.json();
      if (typeof data?.googleClientId === "string" && data.googleClientId.trim()) {
        cachedRuntimeClientId = data.googleClientId.trim();
        return cachedRuntimeClientId;
      }
    }
  } catch {
    /* Backend fetch failure is non-blocking */
  }

  return "";
};

export const setStoredGoogleClientId = (clientId: string): void => {
  if (clientId && clientId.trim()) {
    const cleanId = clientId.trim();
    cachedRuntimeClientId = cleanId;
    try {
      localStorage.setItem("verifact_google_client_id", cleanId);
    } catch {
      /* ignore */
    }

    // Persist to backend and MongoDB so all other browsers/profiles automatically get it
    try {
      fetch("/api/auth/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ googleClientId: cleanId }),
      }).catch(() => {});
    } catch {
      /* non-blocking */
    }
  }
};

export const loadGoogleIdentityScript = async (): Promise<boolean> => {
  if (window.google?.accounts?.oauth2) return true;

  return new Promise((resolve) => {
    const existing = document.querySelector('script[src*="accounts.google.com/gsi/client"]');
    if (existing) {
      const checkLoaded = () => {
        if (window.google?.accounts?.oauth2) {
          resolve(true);
        } else {
          setTimeout(checkLoaded, 100);
        }
      };
      checkLoaded();
      setTimeout(() => resolve(!!window.google?.accounts?.oauth2), 3000);
      return;
    }

    const script = document.createElement("script");
    script.src = "https://accounts.google.com/gsi/client";
    script.async = true;
    script.defer = true;
    script.onload = () => resolve(true);
    script.onerror = () => resolve(false);
    document.head.appendChild(script);
  });
};

export const triggerGoogleOAuthPopup = async (
  clientId: string
): Promise<{ access_token?: string }> => {
  await loadGoogleIdentityScript();

  if (!window.google?.accounts?.oauth2) {
    throw new Error(
      "Google Identity Services failed to load. Please verify your network connection."
    );
  }

  return new Promise((resolve, reject) => {
    try {
      const tokenClient = window.google.accounts.oauth2.initTokenClient({
        client_id: clientId,
        scope: "email profile openid",
        callback: (resp: any) => {
          if (resp?.error) {
            reject(
              new Error(
                resp.error_description || resp.error || "Google sign-in was cancelled"
              )
            );
          } else if (resp?.access_token) {
            resolve({ access_token: resp.access_token });
          } else {
            reject(new Error("No access token returned from Google."));
          }
        },
        error_callback: (err: any) => {
          reject(
            new Error(
              err?.message ||
                "Google Sign-In popup was blocked or failed to initialize."
            )
          );
        },
      });

      tokenClient.requestAccessToken({ prompt: "select_account" });
    } catch (e: any) {
      reject(e);
    }
  });
};export const initGoogleOneTap = async (
  clientId: string,
  onCredentialReceived: (credential: string) => Promise<void>
): Promise<void> => {
  await loadGoogleIdentityScript();
  if (!window.google?.accounts?.id) return;

  try {
    window.google.accounts.id.initialize({
      client_id: clientId,
      callback: async (response: any) => {
        if (response?.credential) {
          await onCredentialReceived(response.credential);
        }
      },
      auto_select: false,
      cancel_on_tap_outside: true,
    });
    window.google.accounts.id.prompt();
  } catch (err) {
    console.warn("[GoogleOneTap] prompt warning:", err);
  }
};
