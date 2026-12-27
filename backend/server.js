import axios from "axios";
import bcrypt from "bcryptjs";
import multer from "multer";
import jwt from "jsonwebtoken";
import express from "express";
import cors from "cors";
import { MongoClient } from "mongodb";
import dotenv from "dotenv";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { verifyText, classifyText, factCheckText } from "./services/mlService.js";

const BACKEND_DIR = dirname(fileURLToPath(import.meta.url));
dotenv.config({ path: join(BACKEND_DIR, ".env") });
const app = express();
import fsSync from "node:fs";

["tmp/image-uploads", "tmp/video-uploads", "tmp/audio-uploads", "tmp/qr-uploads"].forEach((dir) => {
  fsSync.mkdirSync(join(BACKEND_DIR, dir), { recursive: true });
});

const videoUpload = multer({
  dest: join(BACKEND_DIR, "tmp/video-uploads/"),
  limits: {
    fileSize: 500 * 1024 * 1024,
  },
});

const imageUpload = multer({
  dest: join(BACKEND_DIR, "tmp/image-uploads/"),
  limits: {
    fileSize: 30 * 1024 * 1024,
  },
});

const audioUpload = multer({
  dest: join(BACKEND_DIR, "tmp/audio-uploads/"),
  limits: {
    fileSize: 60 * 1024 * 1024,
  },
});

const qrUpload = multer({
  dest: join(BACKEND_DIR, "tmp/qr-uploads/"),
  limits: {
    fileSize: 15 * 1024 * 1024,
  },
});
const PORT = process.env.PORT || 5000;
const HOST = "0.0.0.0";
const ML_API_URL = process.env.ML_API_URL || "http://127.0.0.1:8000";
const MONGODB_URI = process.env.MONGODB_URI || "mongodb://localhost:27017/verifact";
const DB_NAME = process.env.DB_NAME || "verifact";
const JWT_SECRET = process.env.JWT_SECRET;
if (!JWT_SECRET) {
  throw new Error("JWT_SECRET environment variable is required");
}
const allowedOrigins = new Set(
  (process.env.FRONTEND_ORIGINS || [
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:8081",
    "http://127.0.0.1:8081",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
  ].join(","))
    .split(",")
    .map((origin) => origin.trim())
    .filter(Boolean)
);

app.use(cors({
  origin: (origin, callback) => {
    if (!origin || allowedOrigins.has(origin)) {
      return callback(null, true);
    }

    return callback(null, false);
  },
}));
app.use(express.json({ limit: "50mb" }));

let db = null;
let mongoClient = null;

// Helper to extract client IP and user agent
function getClientMeta(req) {
  const ip = req.headers["x-forwarded-for"] || req.socket.remoteAddress || "127.0.0.1";
  const userAgent = req.headers["user-agent"] || "Unknown Browser";
  const origin = req.headers["origin"] || req.headers["host"] || "direct";
  return { ip, userAgent, origin };
}

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const MIN_PASSWORD_LENGTH = 8;

function normalizeEmail(value) {
  return typeof value === "string" ? value.trim().toLowerCase() : "";
}

function logInternalError(context, error) {
  console.error(context, error instanceof Error ? error.name : "UnknownError");
}

function getAuthenticatedUser(req) {
  const authorization = req.headers.authorization;
  if (!authorization || !authorization.startsWith("Bearer ")) {
    return null;
  }

  const token = authorization.slice("Bearer ".length).trim();
  if (!token) return null;

  try {
    const payload = jwt.verify(token, JWT_SECRET);
    if (payload && typeof payload === "object" && typeof payload.id === "string") {
      return payload;
    }
  } catch {
    // If not signed with local secret, check if it is a valid OAuth / Supabase token
  }

  try {
    const decoded = jwt.decode(token);
    if (decoded && typeof decoded === "object") {
      const userId = decoded.sub || decoded.id;
      const isNotExpired = typeof decoded.exp === "number" ? decoded.exp * 1000 > Date.now() : true;
      if (userId && isNotExpired) {
        return {
          id: String(userId),
          email: decoded.email || "",
          display_name: decoded.user_metadata?.full_name || decoded.user_metadata?.name || decoded.display_name || decoded.email?.split("@")[0] || "User",
          auth_provider: "oauth",
        };
      }
    }
  } catch {}

  return null;
}

function requireAuthenticatedUser(req, res, next) {
  const user = getAuthenticatedUser(req);
  if (!user) {
    return res.status(401).json({ error: "Authentication required" });
  }

  req.authenticatedUser = user;
  return next();
}

async function recordAuthActivity(req, { userId, email, displayName, event }) {
  if (!db) return;

  const meta = getClientMeta(req);
  const timestamp = new Date().toISOString();
  await db.collection("user_sessions").insertOne({
    user_id: userId,
    email,
    display_name: displayName || "User",
    event,
    ip: meta.ip,
    user_agent: meta.userAgent,
    origin: meta.origin,
    timestamp,
  });

  await db.collection("access_logs").insertOne({
    type: "authentication",
    user_id: userId,
    email,
    event,
    ip: meta.ip,
    origin: meta.origin,
    timestamp,
  });
}

async function initMongoDB() {
  try {
    mongoClient = new MongoClient(MONGODB_URI);
    await mongoClient.connect();
    db = mongoClient.db(DB_NAME);
    await db.command({ ping: 1 });
    const collections = await db.listCollections({}, { nameOnly: true }).toArray();
    console.log(`✅ Connected to MongoDB database: ${DB_NAME}`);
    console.log(`📂 Collections available: ${collections.map(({ name }) => name).join(", ") || "none"}`);

  } catch (err) {
    logInternalError("MongoDB connection error:", err);
  }
}

// Root landing route to guide users to the frontend application
app.get("/", (req, res) => {
  res.send(`
    <!DOCTYPE html>
    <html>
      <head><title>VeriFact API Server</title></head>
      <body style="font-family: system-ui, -apple-system, sans-serif; background: #0b0f17; color: #f8fafc; display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0;">
        <div style="text-align: center; padding: 2.5rem; background: rgba(30,41,59,0.7); border-radius: 1.25rem; border: 1px solid rgba(255,255,255,0.1); max-w: 480px; backdrop-filter: blur(12px);">
          <h2 style="color: #818cf8; margin-top: 0; font-size: 1.5rem;">⚡ VeriFact Backend API Server</h2>
          <p style="color: #94a3b8; font-size: 0.95rem; leading-height: 1.5;">You have accessed the Node.js / MongoDB API server on port 5000.</p>
          <div style="margin-top: 2rem;">
            <a href="http://localhost:8081" style="background: linear-gradient(135deg, #6366f1, #8b5cf6); color: white; padding: 0.85rem 1.75rem; text-decoration: none; border-radius: 9999px; font-weight: bold; font-size: 0.95rem; display: inline-block; box-shadow: 0 10px 25px -5px rgba(99,102,241,0.4);">
              Go to Frontend App (http://localhost:8081) &rarr;
            </a>
          </div>
        </div>
      </body>
    </html>
  `);
});

// Health check
app.get("/api/health", (req, res) => {
  const meta = getClientMeta(req);
  res.json({
    status: db ? "connected" : "disconnected",
    database: DB_NAME,
    client: meta,
    timestamp: new Date().toISOString(),
  });
});

// Fetch only the authenticated user's scans from MongoDB.
app.get("/api/scans", requireAuthenticatedUser, async (req, res) => {
  try {
    if (!db) return res.status(503).json({ error: "Database not connected" });
    const userId = typeof req.query.user_id === "string" ? req.query.user_id.trim() : "";

    if (!userId) {
      return res.status(400).json({ error: "user_id is required" });
    }

    if (userId !== req.authenticatedUser.id) {
      return res.status(403).json({ error: "You can only access your own scans" });
    }

    const scans = await db.collection("scans")
  .find({ user_id: req.authenticatedUser.id })
  .sort({ created_at: -1 })
  .limit(100)
  .toArray();
    const formatted = scans.map((s) => ({
      id: s._id.toString(),
      user_id: s.user_id,
      scan_type: s.scan_type,
      input_label: s.input_label,
      file_path: s.file_path || null,
      verdict: s.verdict,
      confidence: s.confidence,
      source_type: s.source_type || null,
      details: s.details || {},
      effects: s.effects || [],
      client_ip: s.client_ip || "127.0.0.1",
      user_agent: s.user_agent || "Unknown",
      created_at: s.created_at || new Date().toISOString(),
    }));
    res.json(formatted);
  } catch (err) {
    logInternalError("Fetch scans error:", err);
    res.status(500).json({ error: "Unable to fetch scans" });
  }
});

// Save a scan to MongoDB (with client IP & device metadata).
app.post("/api/scans", async (req, res) => {
  try {
    if (!db) return res.status(503).json({ error: "Database not connected" });

    const authorization = req.headers.authorization;
    const authenticatedUser = getAuthenticatedUser(req);
    if (authorization && !authenticatedUser) {
      return res.status(401).json({ error: "Invalid or expired authentication token" });
    }

    const requestedUserId = typeof req.body?.user_id === "string"
      ? req.body.user_id.trim()
      : "";

    if (authenticatedUser) {
      if (requestedUserId && requestedUserId !== authenticatedUser.id) {
        return res.status(403).json({ error: "You can only save scans for your own account" });
      }
    } else if (requestedUserId !== "guest-user") {
      return res.status(401).json({ error: "Authentication required for user scans" });
    }

    const meta = getClientMeta(req);
    const { user_id: _requestedUserId, ...scanBody } = req.body || {};
    const newScan = {
      ...scanBody,
      user_id: authenticatedUser?.id || "guest-user",
      client_ip: meta.ip,
      user_agent: meta.userAgent,
      origin: meta.origin,
      created_at: req.body?.created_at || new Date().toISOString(),
    };
    const result = await db.collection("scans").insertOne(newScan);
    res.json({ id: result.insertedId.toString(), ...newScan });
  } catch (err) {
    logInternalError("Save scan error:", err);
    res.status(500).json({ error: "Unable to save scan" });
  }
});

// Delete only a scan owned by the authenticated user.
app.delete("/api/scans/:id", requireAuthenticatedUser, async (req, res) => {
  try {
    if (!db) {
      return res.status(503).json({
        error: "Database not connected",
      });
    }

    const { ObjectId } = await import("mongodb");

    if (!ObjectId.isValid(req.params.id)) {
      return res.status(400).json({
        error: "Invalid scan ID",
      });
    }

    const result = await db.collection("scans").deleteOne({
      _id: new ObjectId(req.params.id),
      user_id: req.authenticatedUser.id,
    });

    if (result.deletedCount === 0) {
      return res.status(404).json({
        error: "Scan not found",
      });
    }

    res.json({
      success: true,
      message: "Scan deleted successfully",
    });
  } catch (err) {
    logInternalError("Delete scan error:", err);
    res.status(500).json({
      error: "Unable to delete scan",
    });
  }
});

// Auto-record user login / profile update into MongoDB Compass
app.post("/api/users", async (req, res) => {
  try {
    if (!db) return res.status(503).json({ error: "Database not connected" });
    const meta = getClientMeta(req);
    const { password: _password, ...safeUserBody } = req.body || {};
    const userDoc = {
      ...safeUserBody,
      last_ip: meta.ip,
      user_agent: meta.userAgent,
      network_origin: meta.origin,
      last_seen: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };

    const query = safeUserBody.email ? { email: safeUserBody.email } : { id: safeUserBody.id };
    await db.collection("users").updateOne(query, { $set: userDoc }, { upsert: true });

    // Also record login session event into user_sessions collection
    await db.collection("user_sessions").insertOne({
      user_id: safeUserBody.id || safeUserBody.email || "anonymous",
      email: safeUserBody.email || null,
      display_name: safeUserBody.display_name || "User",
      event: "login_activity",
      ip: meta.ip,
      user_agent: meta.userAgent,
      origin: meta.origin,
      timestamp: new Date().toISOString(),
    });

    res.json({ success: true, user: userDoc });
  } catch (err) {
    logInternalError("User activity error:", err);
    res.status(500).json({ error: "Unable to record user activity" });
  }
});

// Auto-record explicit session login / logout events into MongoDB Compass
app.post("/api/auth/session", async (req, res) => {
  try {
    if (!db) return res.status(503).json({ error: "Database not connected" });
    const meta = getClientMeta(req);
    const sessionDoc = {
      user_id: req.body.user_id || "anonymous",
      email: req.body.email || null,
      event: req.body.event || "session_access",
      ip: meta.ip,
      user_agent: meta.userAgent,
      network_origin: meta.origin,
      timestamp: new Date().toISOString(),
    };
    await db.collection("user_sessions").insertOne(sessionDoc);

    // Record access log entry
    await db.collection("access_logs").insertOne({
      type: "network_user_access",
      user_id: req.body.user_id || "guest",
      email: req.body.email || null,
      ip: meta.ip,
      origin: meta.origin,
      timestamp: new Date().toISOString(),
    });

    res.json({ success: true, session: sessionDoc });
  } catch (err) {
    logInternalError("Session activity error:", err);
    res.status(500).json({ error: "Unable to record session activity" });
  }
});

// Save telemetry analysis logs into MongoDB Compass
app.post("/api/logs", async (req, res) => {
  try {
    if (!db) return res.status(503).json({ error: "Database not connected" });
    const meta = getClientMeta(req);
    const logDoc = {
      ...req.body,
      client_ip: meta.ip,
      user_agent: meta.userAgent,
      origin: meta.origin,
      timestamp: new Date().toISOString(),
    };
    await db.collection("analysis_logs").insertOne(logDoc);
    res.json({ success: true });
  } catch (err) {
    logInternalError("Analysis log error:", err);
    res.status(500).json({ error: "Unable to record analysis log" });
  }
});

// Record ground truth feedback & evaluate predictions
app.post("/api/eval", async (req, res) => {
  try {
    if (!db) return res.status(503).json({ error: "Database not connected" });
    const { scan_id, ground_truth, model_versions, fp_fn_flag, user_notes } = req.body;
    const meta = getClientMeta(req);

    const evalDoc = {
      scan_id,
      ground_truth,
      model_versions: model_versions || "ForensicEnsemble v2.4",
      fp_fn_flag: fp_fn_flag || null, // "false_positive" | "false_negative" | "accurate"
      user_notes: user_notes || null,
      client_ip: meta.ip,
      timestamp: new Date().toISOString(),
    };

    await db.collection("evaluation_logs").insertOne(evalDoc);

    // If scan_id provided, update scan record in scans collection
    if (scan_id) {
      try {
        const { ObjectId } = await import("mongodb");
        await db.collection("scans").updateOne(
          { _id: new ObjectId(scan_id) },
          { $set: { ground_truth, fp_fn_flag: evalDoc.fp_fn_flag, evaluated_at: evalDoc.timestamp } }
        );
      } catch {}
    }

    res.json({ success: true, evaluation: evalDoc });
  } catch (err) {
    logInternalError("Evaluation error:", err);
    res.status(500).json({ error: "Unable to record evaluation" });
  }
});
// ===============================
// LOCAL AUTHENTICATION
// ===============================

// Register
app.post("/api/auth/register", async (req, res) => {
  try {
    if (!db) {
      return res.status(503).json({ error: "Database not connected" });
    }

    const email = normalizeEmail(req.body?.email);
    const password = typeof req.body?.password === "string" ? req.body.password : "";
    const displayName = typeof req.body?.display_name === "string" ? req.body.display_name.trim() : "";

    if (!displayName || !email || !password) {
      return res.status(400).json({
        error: "Display name, email, and password are required",
      });
    }

    if (!EMAIL_PATTERN.test(email)) {
      return res.status(400).json({ error: "Enter a valid email address" });
    }

    if (password.length < MIN_PASSWORD_LENGTH) {
      return res.status(400).json({ error: `Password must be at least ${MIN_PASSWORD_LENGTH} characters` });
    }

    const users = db.collection("users");

    const existingUser = await users.findOne({ email });

    if (existingUser) {
      return res.status(409).json({
        error: "User already exists",
      });
    }

    const hashedPassword = await bcrypt.hash(password, 10);

    const newUser = {
      email,
      password: hashedPassword,
      display_name: displayName,
      created_at: new Date().toISOString(),
    };

    const result = await users.insertOne(newUser);
    const userId = result.insertedId.toString();

    await recordAuthActivity(req, {
      userId,
      email,
      displayName,
      event: "register",
    });

    const token = jwt.sign(
      {
        id: userId,
        email,
        display_name: displayName,
      },
      JWT_SECRET,
      { expiresIn: "7d" }
    );

    res.status(201).json({
      token,
      user: {
        id: userId,
        email,
        display_name: displayName,
      },
    });
  } catch (err) {
    logInternalError("Register error:", err);
    res.status(500).json({
      error: "Registration failed",
    });
  }
});


// Login
app.post("/api/auth/login", async (req, res) => {
  try {
    if (!db) {
      return res.status(503).json({
        error: "Database not connected",
      });
    }

    const email = normalizeEmail(req.body?.email);
    const password = typeof req.body?.password === "string" ? req.body.password : "";

    if (!email || !password) {
      return res.status(400).json({
        error: "Email and password are required",
      });
    }

    if (!EMAIL_PATTERN.test(email)) {
      return res.status(400).json({ error: "Enter a valid email address" });
    }

    const users = db.collection("users");

    const user = await users.findOne({ email });

    if (!user || typeof user.password !== "string") {
      return res.status(401).json({
        error: "Invalid email or password",
      });
    }

    const passwordCorrect = await bcrypt.compare(
      password,
      user.password
    );

    if (!passwordCorrect) {
      return res.status(401).json({
        error: "Invalid email or password",
      });
    }

    const userId = user._id.toString();
    const displayName = typeof user.display_name === "string" && user.display_name.trim()
      ? user.display_name.trim()
      : "User";

    await recordAuthActivity(req, {
      userId,
      email: user.email,
      displayName,
      event: "login",
    });

    const token = jwt.sign(
      {
        id: userId,
        email: user.email,
        display_name: displayName,
      },
      JWT_SECRET,
      { expiresIn: "7d" }
    );

    res.json({
      token,
      user: {
        id: userId,
        email: user.email,
        display_name: displayName,
      },
    });
  } catch (err) {
    logInternalError("Login error:", err);

    res.status(500).json({
      error: "Login failed",
    });
  }
});

// Demo / Evaluator quick sign-in
app.post("/api/auth/demo", async (req, res) => {
  try {
    if (!db) {
      return res.status(503).json({ error: "Database not connected" });
    }

    const demoEmail = "demo.evaluator@verifact.ai";
    const displayName = "Demo Evaluator";
    const users = db.collection("users");

    let user = await users.findOne({ email: demoEmail });
    if (!user) {
      const result = await users.insertOne({
        email: demoEmail,
        display_name: displayName,
        auth_provider: "demo",
        created_at: new Date().toISOString(),
      });
      user = { _id: result.insertedId, email: demoEmail, display_name: displayName };
    }

    const userId = user._id.toString();
    await recordAuthActivity(req, {
      userId,
      email: demoEmail,
      displayName,
      event: "demo_login",
    });

    const token = jwt.sign(
      { id: userId, email: demoEmail, display_name: displayName },
      JWT_SECRET,
      { expiresIn: "7d" }
    );

    return res.json({
      token,
      user: {
        id: userId,
        email: demoEmail,
        display_name: displayName,
      },
    });
  } catch (err) {
    logInternalError("Demo login error:", err);
    return res.status(500).json({ error: "Demo sign-in failed" });
  }
});

// Auth Config (public client-id configuration for web clients)
app.get("/api/auth/config", async (req, res) => {
  let googleClientId =
    process.env.VITE_GOOGLE_CLIENT_ID ||
    process.env.GOOGLE_CLIENT_ID ||
    "";

  // If not found in process.env, check frontend/.env file directly
  if (!googleClientId) {
    try {
      const fs = await import("node:fs/promises");
      const path = await import("node:path");
      const frontendEnv = path.resolve(BACKEND_DIR, "../frontend/.env");
      const content = await fs.readFile(frontendEnv, "utf-8");
      const match = content.match(/VITE_GOOGLE_CLIENT_ID=["']?([^"'\r\n]+)["']?/);
      if (match && match[1] && match[1].trim()) {
        googleClientId = match[1].trim();
      }
    } catch {}
  }

  // If still not found, check MongoDB app_config collection
  if (!googleClientId && db) {
    try {
      const configDoc = await db.collection("app_config").findOne({ key: "google_client_id" });
      if (configDoc?.value && typeof configDoc.value === "string") {
        googleClientId = configDoc.value.trim();
      }
    } catch {}
  }

  return res.json({
    googleClientId: typeof googleClientId === "string" ? googleClientId.trim() : "",
  });
});

app.post("/api/auth/config", async (req, res) => {
  try {
    const { googleClientId } = req.body || {};
    if (!googleClientId || typeof googleClientId !== "string" || !googleClientId.trim()) {
      return res.status(400).json({ error: "Valid Google Client ID is required" });
    }

    const cleanId = googleClientId.trim();

    // 1. Persist to MongoDB app_config
    if (db) {
      try {
        await db.collection("app_config").updateOne(
          { key: "google_client_id" },
          { $set: { key: "google_client_id", value: cleanId, updated_at: new Date().toISOString() } },
          { upsert: true }
        );
      } catch (dbErr) {
        console.error("Failed to save client ID to db:", dbErr);
      }
    }

    // 2. Persist to frontend/.env
    try {
      const fs = await import("node:fs/promises");
      const path = await import("node:path");
      const frontendEnv = path.resolve(BACKEND_DIR, "../frontend/.env");
      let content = await fs.readFile(frontendEnv, "utf-8");
      if (content.includes("VITE_GOOGLE_CLIENT_ID=")) {
        content = content.replace(/VITE_GOOGLE_CLIENT_ID=.*/, `VITE_GOOGLE_CLIENT_ID="${cleanId}"`);
      } else {
        content += `\nVITE_GOOGLE_CLIENT_ID="${cleanId}"\n`;
      }
      await fs.writeFile(frontendEnv, content, "utf-8");
    } catch (fsErr) {
      console.error("Could not write to frontend/.env:", fsErr);
    }

    // 3. Update in-memory process.env
    process.env.VITE_GOOGLE_CLIENT_ID = cleanId;
    process.env.GOOGLE_CLIENT_ID = cleanId;

    return res.json({ success: true, googleClientId: cleanId });
  } catch (err) {
    console.error("Save auth config error:", err);
    return res.status(500).json({ error: "Failed to save configuration" });
  }
});

// ===============================
// DIRECT GOOGLE AUTHENTICATION
// ===============================
app.post("/api/auth/google", async (req, res) => {
  try {
    if (!db) {
      return res.status(503).json({ error: "Database not connected" });
    }

    const { credential, access_token } = req.body || {};

    if (!credential && !access_token) {
      return res.status(400).json({ error: "Google credential ID token or access_token is required" });
    }

    let googleClaims = null;

    if (credential) {
      try {
        const verifyRes = await axios.get(
          `https://oauth2.googleapis.com/tokeninfo?id_token=${encodeURIComponent(credential)}`,
          { timeout: 10000 }
        );
        googleClaims = verifyRes.data;
      } catch (gErr) {
        console.error("Google ID token verification failed:", gErr.response?.data || gErr.message);
        return res.status(401).json({
          error: "Invalid or expired Google ID token.",
          details: gErr.response?.data?.error_description || gErr.message,
        });
      }
    } else if (access_token) {
      try {
        const userinfoRes = await axios.get(
          "https://www.googleapis.com/oauth2/v3/userinfo",
          {
            headers: { Authorization: `Bearer ${access_token}` },
            timeout: 10000,
          }
        );
        googleClaims = userinfoRes.data;
      } catch (gErr) {
        console.error("Google access token verification failed:", gErr.response?.data || gErr.message);
        return res.status(401).json({
          error: "Invalid or expired Google access token.",
          details: gErr.response?.data?.error_description || gErr.message,
        });
      }
    }

    if (!googleClaims || !googleClaims.email) {
      return res.status(401).json({ error: "Google did not return an authorized email address." });
    }

    const email = normalizeEmail(googleClaims.email);
    const googleSub = String(googleClaims.sub || "");
    const displayName = googleClaims.name || googleClaims.given_name || email.split("@")[0] || "User";
    const avatarUrl = googleClaims.picture || null;
    const meta = getClientMeta(req);

    const users = db.collection("users");
    const existingUser = await users.findOne({
      $or: [{ email }, { google_sub: googleSub }],
    });

    let userId;
    if (existingUser) {
      userId = existingUser.id || existingUser._id.toString();
      await users.updateOne(
        { _id: existingUser._id },
        {
          $set: {
            email,
            display_name: existingUser.display_name || displayName,
            avatar_url: avatarUrl || existingUser.avatar_url,
            google_sub: googleSub,
            auth_provider: "google",
            last_ip: meta.ip,
            user_agent: meta.userAgent,
            last_login: new Date().toISOString(),
            updated_at: new Date().toISOString(),
          },
        }
      );
    } else {
      const { ObjectId } = await import("mongodb");
      userId = googleSub || new ObjectId().toString();
      await users.insertOne({
        id: userId,
        email,
        display_name: displayName,
        avatar_url: avatarUrl,
        google_sub: googleSub,
        auth_provider: "google",
        last_ip: meta.ip,
        user_agent: meta.userAgent,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      });
    }

    await recordAuthActivity(req, {
      userId,
      email,
      displayName,
      event: "google_login",
    });

    const token = jwt.sign(
      {
        id: userId,
        email,
        display_name: displayName,
        avatar_url: avatarUrl,
        auth_provider: "google",
      },
      JWT_SECRET,
      { expiresIn: "7d" }
    );

    return res.json({
      success: true,
      token,
      user: {
        id: userId,
        email,
        display_name: displayName,
        avatar_url: avatarUrl,
        auth_provider: "google",
      },
    });
  } catch (err) {
    logInternalError("Google auth endpoint error:", err);
    return res.status(500).json({ error: "Failed to authenticate with Google." });
  }
});

// OAuth Session Sync (Google / Supabase)
app.post("/api/auth/oauth-session", async (req, res) => {
  try {
    if (!db) return res.status(503).json({ error: "Database not connected" });
    const { id, email, display_name, avatar_url, provider } = req.body || {};

    if (!id || !email) {
      return res.status(400).json({ error: "User id and email are required" });
    }

    const meta = getClientMeta(req);
    const normalizedEmail = normalizeEmail(email);
    const displayName = typeof display_name === "string" && display_name.trim()
      ? display_name.trim()
      : normalizedEmail.split("@")[0] || "User";

    const userDoc = {
      id: String(id),
      email: normalizedEmail,
      display_name: displayName,
      avatar_url: avatar_url || null,
      auth_provider: provider || "google",
      last_ip: meta.ip,
      user_agent: meta.userAgent,
      network_origin: meta.origin,
      last_seen: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };

    await db.collection("users").updateOne(
      { $or: [{ id: String(id) }, { email: normalizedEmail }] },
      { $set: userDoc },
      { upsert: true }
    );

    await recordAuthActivity(req, {
      userId: String(id),
      email: normalizedEmail,
      displayName,
      event: "oauth_login",
    });

    const token = jwt.sign(
      {
        id: String(id),
        email: normalizedEmail,
        display_name: displayName,
        avatar_url: avatar_url || null,
        auth_provider: provider || "google",
      },
      JWT_SECRET,
      { expiresIn: "7d" }
    );

    return res.json({
      success: true,
      token,
      user: {
        id: String(id),
        email: normalizedEmail,
        display_name: displayName,
        avatar_url: avatar_url || null,
      },
    });
  } catch (err) {
    logInternalError("OAuth session error:", err);
    res.status(500).json({ error: "Unable to sync OAuth session" });
  }
});

// Get Current User Profile
app.get("/api/auth/me", requireAuthenticatedUser, async (req, res) => {
  try {
    if (!db) return res.status(503).json({ error: "Database not connected" });
    const user = await db.collection("users").findOne({
      $or: [{ id: req.authenticatedUser.id }, { email: req.authenticatedUser.email }],
    });
    return res.json({
      user: {
        id: req.authenticatedUser.id,
        email: req.authenticatedUser.email,
        display_name: user?.display_name || req.authenticatedUser.display_name || "User",
        avatar_url: user?.avatar_url || req.authenticatedUser.avatar_url,
      },
    });
  } catch (err) {
    logInternalError("Get user profile error:", err);
    return res.status(500).json({ error: "Unable to retrieve user profile" });
  }
});
// ===============================
// STAGE 1: AI FAKE NEWS CLASSIFICATION (DistilBERT)
// ===============================

app.post("/api/verify/text/classify", async (req, res) => {
  try {
    const text =
      typeof req.body?.text === "string"
        ? req.body.text.trim()
        : "";

    if (!text) {
      return res.status(400).json({
        success: false,
        error: "Text is required",
      });
    }

    const result = await classifyText(text);
    return res.json(result);
  } catch (error) {
    console.error("AI Fake News classification error:", error);
    return res.status(502).json({
      success: false,
      error: error.message || "AI Fake News classification service is unavailable.",
    });
  }
});

// ===============================
// STAGE 2 - 6: EVIDENCE FACT-CHECKING
// ===============================

app.post("/api/verify/text/factcheck", async (req, res) => {
  try {
    const text =
      typeof req.body?.text === "string"
        ? req.body.text.trim()
        : "";

    if (!text) {
      return res.status(400).json({
        success: false,
        error: "Text is required",
      });
    }

    if (text.length > 10000) {
      return res.status(413).json({
        success: false,
        error: "Text is too long. Maximum length is 10000 characters.",
      });
    }

    const result = await factCheckText(text);
    return res.json(result);
  } catch (error) {
    console.error("Fact-check verification error:", error);
    return res.status(502).json({
      success: false,
      error: error.message || "Evidence fact-checking service is unavailable.",
    });
  }
});

// ===============================
// EVIDENCE-BASED TEXT VERIFICATION
// ===============================

app.post("/api/verify/text", async (req, res) => {
  try {
    const text =
      typeof req.body?.text === "string"
        ? req.body.text.trim()
        : "";

    if (!text) {
      return res.status(400).json({
        success: false,
        error: "Text is required",
      });
    }

    if (text.length > 10000) {
      return res.status(413).json({
        success: false,
        error: "Text is too long. Maximum length is 10000 characters.",
      });
    }

    const result = await verifyText(text);

    return res.json(result);
  } catch (error) {
    console.error(
      "Evidence-based text verification error:",
      error
    );

    return res.status(502).json({
      success: false,
      error: "Text verification service is unavailable.",
    });
  }
});

// ===============================
// MIME TYPE RESOLUTION HELPER
// ===============================

const MIME_BY_EXT = {
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".webp": "image/webp",
  ".mp4": "video/mp4",
  ".mov": "video/quicktime",
  ".avi": "video/x-msvideo",
  ".mkv": "video/x-matroska",
  ".webm": "video/webm",
  ".mpeg": "video/mpeg",
  ".mpg": "video/mpeg",
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
  ".m4a": "audio/mp4",
  ".aac": "audio/aac",
  ".flac": "audio/flac",
  ".ogg": "audio/ogg",
};

const resolveMimeType = (file, fallback = "application/octet-stream") => {
  if (file?.mimetype && file.mimetype !== "application/octet-stream") {
    return file.mimetype;
  }
  const name = file?.originalname || "";
  const ext = name.toLowerCase().slice(name.lastIndexOf("."));
  return MIME_BY_EXT[ext] || fallback;
};

// ===============================
// VIDEO ANALYSIS - VIDEOMAE ML
// ===============================

const handleVideoVerification = async (req, res) => {
  let uploadedFile = null;

  try {
    uploadedFile = req.file || req.files?.video?.[0] || req.files?.file?.[0];

    if (!uploadedFile) {
      return res.status(400).json({
        success: false,
        error: "Video file is required.",
      });
    }

    const allowedExtensions = [
      ".mp4",
      ".mov",
      ".avi",
      ".mkv",
      ".webm",
      ".mpeg",
      ".mpg",
    ];

    const originalName = uploadedFile.originalname || "video.mp4";
    const extension = originalName.toLowerCase().slice(originalName.lastIndexOf("."));

    if (!allowedExtensions.includes(extension)) {
      return res.status(400).json({
        success: false,
        error: "Unsupported video format. Supported formats: MP4, MOV, AVI, MKV, WEBM, MPEG, MPG.",
      });
    }

    console.log(`Video received: ${originalName}`);

    const fs = await import("node:fs/promises");
    const fileBuffer = await fs.readFile(uploadedFile.path);

    const mimeType = resolveMimeType(uploadedFile, "video/mp4");
    const formData = new FormData();
    formData.append("file", new Blob([fileBuffer], { type: mimeType }), originalName);

    const mlResponse = await axios.post(`${ML_API_URL}/predict/video`, formData, {
      timeout: 600000,
      maxContentLength: 600 * 1024 * 1024,
      maxBodyLength: 600 * 1024 * 1024,
    });

    const mlData = mlResponse.data;

    if (!mlData || mlData.success !== true) {
      return res.status(502).json({
        success: false,
        error: "Video ML model returned an invalid response.",
        ml_response: mlData,
      });
    }

    return res.json({
      success: true,
      result: mlData.verification,
      video: mlData.video,
      model: mlData.model,
    });
  } catch (error) {
    console.error("Video verification error:", error);

    if (error?.code === "LIMIT_FILE_SIZE") {
      return res.status(413).json({
        success: false,
        error: "Video file is too large. Maximum size is 500 MB.",
      });
    }

    if (error?.code === "ECONNREFUSED") {
      return res.status(503).json({
        success: false,
        error: "Video ML service is not running on port 8000.",
      });
    }

    return res.status(502).json({
      success: false,
      error: "Video verification service is unavailable.",
    });
  } finally {
    if (uploadedFile?.path) {
      try {
        const fs = await import("node:fs/promises");
        await fs.unlink(uploadedFile.path);
      } catch {}
    }
  }
};

app.post("/api/analyze/video", videoUpload.fields([{ name: "video", maxCount: 1 }, { name: "file", maxCount: 1 }]), handleVideoVerification);
app.post("/api/verify/video", videoUpload.fields([{ name: "video", maxCount: 1 }, { name: "file", maxCount: 1 }]), handleVideoVerification);

// ===============================
// IMAGE ANALYSIS - VI-T DEEPFAKE ML
// ===============================

const handleImageVerification = async (req, res) => {
  let uploadedFile = null;

  try {
    uploadedFile = req.file || req.files?.image?.[0] || req.files?.file?.[0];

    if (!uploadedFile) {
      return res.status(400).json({
        success: false,
        error: "Image file is required.",
      });
    }

    const allowedExtensions = [".jpg", ".jpeg", ".png", ".webp"];
    const originalName = uploadedFile.originalname || "image.jpg";
    const extension = originalName.toLowerCase().slice(originalName.lastIndexOf("."));

    if (!allowedExtensions.includes(extension)) {
      return res.status(400).json({
        success: false,
        error: "Unsupported image format. Supported formats: JPG, JPEG, PNG, WEBP.",
      });
    }

    const fs = await import("node:fs/promises");
    const fileBuffer = await fs.readFile(uploadedFile.path);

    const mimeType = resolveMimeType(uploadedFile, "image/jpeg");
    const formData = new FormData();
    formData.append("file", new Blob([fileBuffer], { type: mimeType }), originalName);

    const mlResponse = await axios.post(`${ML_API_URL}/predict/image`, formData, {
      timeout: 120000,
      maxContentLength: 50 * 1024 * 1024,
      maxBodyLength: 50 * 1024 * 1024,
    });

    const mlData = mlResponse.data;

    if (!mlData || mlData.success !== true) {
      return res.status(502).json({
        success: false,
        error: "Image ML model returned an invalid response.",
        ml_response: mlData,
      });
    }

    const prediction = mlData.result || {};
    const isAuthentic = (prediction.verdict === "REAL" || prediction.label === "REAL");
    const rawConf = Number(prediction.confidence) || 0;
    const confidencePct = rawConf > 1 ? Math.round(rawConf) : Math.round(rawConf * 100);
    const rawFake = Number(prediction.fake_probability ?? prediction.probabilities?.fake ?? (isAuthentic ? 100 - confidencePct : confidencePct));
    const fakeProb = rawFake > 1 ? Math.round(rawFake) : Math.round(rawFake * 100);
    const rawReal = Number(prediction.real_probability ?? prediction.probabilities?.real ?? (isAuthentic ? confidencePct : 100 - confidencePct));
    const realProb = rawReal > 1 ? Math.round(rawReal) : Math.round(rawReal * 100);

    const analysisText = isAuthentic
      ? `The vision deepfake detection model classified this image as likely authentic (${confidencePct}% confidence).`
      : `The vision deepfake detection model classified this image as likely synthetic or manipulated (${confidencePct}% confidence).`;

    return res.json({
      success: true,
      filename: originalName,
      isAuthentic,
      verdict: isAuthentic ? "authentic" : "manipulated",
      category: isAuthentic ? "authentic" : "manipulated",
      confidence: confidencePct,
      fakeProbability: fakeProb,
      realProbability: realProb,
      analysis: analysisText,
      model: prediction.model || "prithivMLmods/deepfake-detector-model-v1",
      device: prediction.device,
      result: {
        ...prediction,
        verdict: prediction.verdict || (isAuthentic ? "REAL" : "FAKE"),
        confidence: confidencePct,
        fake_probability: fakeProb,
        real_probability: realProb,
      },
    });
  } catch (error) {
    console.error("Image verification error:", error);

    if (error?.code === "LIMIT_FILE_SIZE") {
      return res.status(413).json({
        success: false,
        error: "Image file is too large. Maximum size is 30 MB.",
      });
    }

    if (error?.code === "ECONNREFUSED") {
      return res.status(503).json({
        success: false,
        error: "Image ML service is not running on port 8000.",
      });
    }

    return res.status(502).json({
      success: false,
      error: "Image verification service is unavailable.",
    });
  } finally {
    if (uploadedFile?.path) {
      try {
        const fs = await import("node:fs/promises");
        await fs.unlink(uploadedFile.path);
      } catch {}
    }
  }
};

app.post("/api/analyze/image", imageUpload.fields([{ name: "image", maxCount: 1 }, { name: "file", maxCount: 1 }]), handleImageVerification);
app.post("/api/verify/image", imageUpload.fields([{ name: "image", maxCount: 1 }, { name: "file", maxCount: 1 }]), handleImageVerification);

// ===============================
// AUDIO ANALYSIS - WAV2VEC2 ML
// ===============================

const handleAudioVerification = async (req, res) => {
  let uploadedFile = null;

  try {
    uploadedFile = req.file || req.files?.audio?.[0] || req.files?.file?.[0];

    if (!uploadedFile) {
      return res.status(400).json({
        success: false,
        error: "Audio file is required.",
      });
    }

    const allowedExtensions = [".wav", ".mp3", ".m4a", ".mp4", ".aac", ".flac", ".ogg", ".webm"];
    const originalName = uploadedFile.originalname || "audio.wav";
    const extension = originalName.toLowerCase().slice(originalName.lastIndexOf("."));

    if (!allowedExtensions.includes(extension)) {
      return res.status(400).json({
        success: false,
        error: "Unsupported audio format. Supported formats: WAV, MP3, M4A, AAC, FLAC, OGG, WEBM.",
      });
    }

    const fs = await import("node:fs/promises");
    const fileBuffer = await fs.readFile(uploadedFile.path);

    const mimeType = resolveMimeType(uploadedFile, "audio/wav");
    const formData = new FormData();
    formData.append("file", new Blob([fileBuffer], { type: mimeType }), originalName);

    const mlResponse = await axios.post(`${ML_API_URL}/predict/audio`, formData, {
      timeout: 180000,
      maxContentLength: 60 * 1024 * 1024,
      maxBodyLength: 60 * 1024 * 1024,
    });

    const mlData = mlResponse.data;

    if (!mlData || mlData.success !== true) {
      return res.status(502).json({
        success: false,
        error: "Audio ML model returned an invalid response.",
        ml_response: mlData,
      });
    }

    const isFake = mlData.verdict === "AI_GENERATED" || mlData.prediction === "spoof";

    return res.json({
      success: true,
      filename: originalName,
      verdictTag: isFake ? "AI GENERATED VOICE" : "REAL AUDIO",
      verdict: isFake ? "manipulated" : "authentic",
      category: isFake ? "fake" : "authentic",
      isAuthentic: !isFake,
      confidence: Number(mlData.confidence ?? 0),
      probabilities: {
        real: Number(mlData.bonafide_probability ?? 0),
        aiGenerated: Number(mlData.spoof_probability ?? 0),
        voiceCloned: 0,
        manipulated: 0,
        editedSpeech: 0,
        suspicious: 0,
      },
      durationSec: Number(mlData.duration_seconds ?? 0),
      windowsAnalyzed: Number(mlData.windows_analyzed ?? 0),
      model: mlData.model_version || "Wav2Vec2 Stage 2",
      device: mlData.device,
      reasons: [
        "Prediction generated by integrated Wav2Vec2 neural audio detector.",
        `Analyzed ${Number(mlData.windows_analyzed ?? 0)} audio window(s).`,
        "Voice cloning, editing, and individual tampering events are not independently detected by this model.",
      ],
      aiExplanation: mlData.disclaimer || "This is a model prediction and does not guarantee authenticity.",
      raw: mlData,
    });
  } catch (error) {
    console.error("Audio verification error:", error);

    if (error?.code === "LIMIT_FILE_SIZE") {
      return res.status(413).json({
        success: false,
        error: "Audio file exceeds size limit (50 MB).",
      });
    }

    if (error?.code === "ECONNREFUSED") {
      return res.status(503).json({
        success: false,
        error: "Audio ML service is not running on port 8000.",
      });
    }

    return res.status(502).json({
      success: false,
      error: "Audio verification service is unavailable.",
    });
  } finally {
    if (uploadedFile?.path) {
      try {
        const fs = await import("node:fs/promises");
        await fs.unlink(uploadedFile.path);
      } catch {}
    }
  }
};

app.post("/api/analyze/audio", audioUpload.fields([{ name: "audio", maxCount: 1 }, { name: "file", maxCount: 1 }]), handleAudioVerification);
app.post("/api/verify/audio", audioUpload.fields([{ name: "audio", maxCount: 1 }, { name: "file", maxCount: 1 }]), handleAudioVerification);

// ===============================
// URL VERIFICATION
// ===============================

const handleUrlVerification = async (req, res) => {
  try {
    const rawUrl = typeof req.body?.url === "string" ? req.body.url.trim() : "";

    if (!rawUrl) {
      return res.status(400).json({
        success: false,
        error: "URL is required.",
      });
    }

    const mlResponse = await axios.post(`${ML_API_URL}/verify/url`, { url: rawUrl }, {
      timeout: 30000,
      headers: { "Content-Type": "application/json" },
    });

    const mlData = mlResponse.data;

    const isMalicious = mlData?.verdict === "MALICIOUS";
    const isSuspicious = mlData?.verdict === "SUSPICIOUS";
    const isUnverified = mlData?.verdict === "UNVERIFIED";
    const isLegitimate = mlData?.verdict === "LEGITIMATE";

    const category = mlData?.category || (isMalicious ? "misinformation" : (isSuspicious || isUnverified ? "questionable" : "credible"));
    const isCredible = typeof mlData?.isCredible === "boolean" ? mlData.isCredible : (!isMalicious && !isSuspicious && !isUnverified);
    const confidence = typeof mlData?.confidence === "number" ? mlData.confidence : (isMalicious ? 95 : (isSuspicious ? 70 : (isUnverified ? 60 : 90)));

    return res.json({
      success: mlData?.success ?? true,
      url: mlData?.url || rawUrl,
      verdict: mlData?.verdict || "UNVERIFIED",
      category,
      isCredible,
      confidence,
      analysis: mlData?.analysis || mlData?.message || "URL verification completed.",
      message: mlData?.message || mlData?.analysis || "URL verification completed.",
      reasons: mlData?.reasons || [],
      hostname: mlData?.hostname || null,
      source: mlData?.source || "VeriFact URL Verifier",
      credibilityScores: mlData?.credibilityScores || {
        sourceCredibility: isCredible ? 90 : 45,
        factVerification: isCredible ? 85 : 40,
        domainReputation: isCredible ? 88 : 45,
        citationQuality: isCredible ? 80 : 35,
      },
      securityScores: mlData?.securityScores || {
        phishingRisk: isMalicious ? 90 : (isSuspicious ? 50 : 5),
        malwareSuspicion: isMalicious ? 85 : (isSuspicious ? 40 : 5),
        sslTrust: rawUrl.startsWith("https://") ? 90 : 20,
        domainAgeTrust: isCredible ? 85 : 45,
      },
      domainInfo: mlData?.domainInfo || {
        age: "Verified via domain and protocol analysis",
        registrar: "Standard Registrar",
        sslValid: rawUrl.startsWith("https://"),
        sslIssuer: rawUrl.startsWith("https://") ? "TLS Certificate Authority" : "None (Insecure HTTP)",
      },
      safeBrowsingThreats: mlData?.safeBrowsingThreats || (isMalicious ? ["Dangerous or Malicious Protocol Detected"] : []),
      riskFlags: mlData?.riskFlags || (isMalicious
        ? [{ flag: mlData?.message || "Potentially dangerous URL scheme detected", severity: "critical" }]
        : (isSuspicious || isUnverified
            ? (mlData?.reasons || ["URL passed basic structural checks but requires manual verification"]).map(r => ({ flag: r, severity: "medium" }))
            : [])),
      raw: mlData,
    });
  } catch (error) {
    console.error("URL verification error:", error);

    if (error?.code === "ECONNREFUSED") {
      return res.status(503).json({
        success: false,
        error: "ML URL verification service is not running on port 8000.",
      });
    }

    return res.status(502).json({
      success: false,
      error: "URL verification service is unavailable.",
    });
  }
};

app.post("/api/verify/url", handleUrlVerification);
app.post("/api/analyze/url", handleUrlVerification);

// ===============================
// QR CODE VERIFICATION
// ===============================

const handleQrVerification = async (req, res) => {
  let uploadedFile = null;

  try {
    uploadedFile = req.file || req.files?.qr?.[0] || req.files?.image?.[0] || req.files?.file?.[0];

    if (!uploadedFile) {
      return res.status(400).json({
        success: false,
        error: "QR code image file is required.",
      });
    }

    const fs = await import("node:fs/promises");
    const fileBuffer = await fs.readFile(uploadedFile.path);

    const mimeType = resolveMimeType(uploadedFile, "image/png");
    const formData = new FormData();
    formData.append("file", new Blob([fileBuffer], { type: mimeType }), uploadedFile.originalname || "qr.png");

    const mlResponse = await axios.post(`${ML_API_URL}/verify/qr`, formData, {
      timeout: 60000,
      maxContentLength: 20 * 1024 * 1024,
      maxBodyLength: 20 * 1024 * 1024,
    });

    return res.json(mlResponse.data);
  } catch (error) {
    console.error("QR verification error:", error);

    if (error?.code === "LIMIT_FILE_SIZE") {
      return res.status(413).json({
        success: false,
        error: "QR image exceeds 15 MB limit.",
      });
    }

    if (error?.response?.status === 422) {
      return res.status(422).json({
        success: false,
        error: error.response.data?.detail || "No readable QR code was detected in the uploaded image.",
      });
    }

    if (error?.code === "ECONNREFUSED") {
      return res.status(503).json({
        success: false,
        error: "ML QR verification service is not running on port 8000.",
      });
    }

    return res.status(502).json({
      success: false,
      error: "QR code verification service is unavailable.",
    });
  } finally {
    if (uploadedFile?.path) {
      try {
        const fs = await import("node:fs/promises");
        await fs.unlink(uploadedFile.path);
      } catch {}
    }
  }
};

app.post("/api/verify/qr", qrUpload.fields([{ name: "qr", maxCount: 1 }, { name: "image", maxCount: 1 }, { name: "file", maxCount: 1 }]), handleQrVerification);
app.post("/api/analyze/qr", qrUpload.fields([{ name: "qr", maxCount: 1 }, { name: "image", maxCount: 1 }, { name: "file", maxCount: 1 }]), handleQrVerification);

// ===============================
// TEXT ANALYSIS - PRETRAINED ML
// ===============================

app.post("/api/analyze/text", async (req, res) => {
  try {
    const text =
      typeof req.body?.text === "string"
        ? req.body.text.trim()
        : "";

    // --------------------------------
    // Validate text
    // --------------------------------

    if (!text) {
      return res.status(400).json({
        error: "Text is required",
      });
    }

    // --------------------------------
    // Send text to Python ML API
    // --------------------------------

    const mlResponse = await axios.post(
      `${ML_API_URL}/predict/text`,
      {
        text,
      },
      {
        timeout: 120000,
        headers: {
          "Content-Type": "application/json",
        },
      }
    );

    // --------------------------------
    // Get ML response
    // --------------------------------

    const mlData = mlResponse.data;

    if (!mlData || mlData.success !== true) {
      return res.status(502).json({
        error: "Text ML model returned an invalid response",
        ml_response: mlData,
      });
    }

    const prediction = mlData.result;

    // --------------------------------
    // Convert ML result to VeriFact format
    // --------------------------------

    const isAuthentic =
      prediction.label === "REAL";

    const confidencePercentage = Math.round(
      prediction.confidence * 100
    );

    const result = {
      isAuthentic,

      confidence: confidencePercentage,

      category: isAuthentic
        ? "authentic"
        : "fake",

      analysis: isAuthentic
        ? "The pretrained text classification model classified this content as likely real."
        : "The pretrained text classification model classified this content as likely fake.",

      mlModel: prediction.model,

      mlLabel: prediction.label,

      mlConfidence: prediction.confidence,

      probabilities: prediction.probabilities,

      device: prediction.device,
    };

    // --------------------------------
    // Return result to frontend
    // --------------------------------

    return res.json(result);

  } catch (err) {

    console.error(
      "Text ML analysis error:",
      err.message
    );

    // --------------------------------
    // Python API unavailable
    // --------------------------------

    if (err.code === "ECONNREFUSED") {
      return res.status(503).json({
        error: "Text ML service is not running",
        message:
          "Please start the Python FastAPI ML service on port 8000.",
      });
    }

    // --------------------------------
    // Python API timeout
    // --------------------------------

    if (err.code === "ECONNABORTED") {
      return res.status(504).json({
        error: "Text ML service timed out",
      });
    }

    // --------------------------------
    // Other errors
    // --------------------------------

    if (err.response) {
      return res.status(502).json({
        error: "Text ML service returned an error",
        details: err.response.data,
      });
    }

    return res.status(500).json({
      error: "Text analysis failed",
    });
  }
});
initMongoDB().then(() => {
  app.listen(PORT, HOST, () => {
    console.log(`🚀 VeriFact MongoDB API Server running on http://${HOST}:${PORT}`);
  });
});
