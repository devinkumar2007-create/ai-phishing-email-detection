(() => {
  "use strict";

  const reducedMotion = window.matchMedia(
    "(prefers-reduced-motion: reduce)"
  ).matches;
  const supportsHover = window.matchMedia(
    "(hover: hover) and (pointer: fine)"
  ).matches;

  // Shared lifecycle controller so window/document listeners and rAF timers clean up cleanly
  const lifecycle = new AbortController();
  const { signal } = lifecycle;
  const activeCancels = new Set();

  window.addEventListener(
    "pagehide",
    () => {
      activeCancels.forEach((fn) => fn());
      activeCancels.clear();
      lifecycle.abort();
    },
    { once: true }
  );

  /* ------------------------------------------------------------------------
     0. Real-Time 3D Hero Stage Orbit & Interactive 3D Card Tilt Engine
     ------------------------------------------------------------------------ */
  function init3DEngine() {
    if (reducedMotion || !supportsHover) return;

    // 0A. Hero 3D interactive parallax rig + floor parallax (crisp & level at rest, 3D orbit on hover)
    const heroSection = document.getElementById("hero-section");
    const rig = document.getElementById("hero-3d-rig");
    const floor = heroSection ? heroSection.querySelector(".hero-3d-floor") : null;
    if (heroSection && rig) {
      const REST_X = 0;
      const REST_Y = 0;
      let targetX = REST_X;
      let targetY = REST_Y;
      let curX = REST_X;
      let curY = REST_Y;
      let rafId = null;
      let heroRect = null;

      function stopRigLoop() {
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        rig.classList.remove("is-orbiting");
      }

      activeCancels.add(stopRigLoop);

      function invalidateHeroRect() {
        heroRect = null;
        if (window.innerWidth <= 1120) {
          stopRigLoop();
          rig.style.transform = "";
          if (floor) floor.style.setProperty("--fx", "0px");
        }
      }

      function animateRig() {
        curX += (targetX - curX) * 0.14;
        curY += (targetY - curY) * 0.14;
        if (Math.abs(targetX - curX) > 0.03 || Math.abs(targetY - curY) > 0.03) {
          rig.style.transform = `rotateY(${curX.toFixed(2)}deg) rotateX(${curY.toFixed(2)}deg)`;
          rafId = requestAnimationFrame(animateRig);
        } else {
          curX = targetX;
          curY = targetY;
          // Clear inline transform at rest (0, 0) so the screenshot renders 100% pixel-sharp
          rig.style.transform =
            curX === 0 && curY === 0
              ? ""
              : `rotateY(${curX.toFixed(2)}deg) rotateX(${curY.toFixed(2)}deg)`;
          rafId = null;
          rig.classList.remove("is-orbiting");
        }
      }

      heroSection.addEventListener(
        "pointerenter",
        () => {
          if (window.innerWidth <= 1120) return;
          heroRect = heroSection.getBoundingClientRect();
        },
        { signal }
      );

      heroSection.addEventListener(
        "pointermove",
        (e) => {
          if (window.innerWidth <= 1120 || e.pointerType === "touch") return;
          if (!heroRect) heroRect = heroSection.getBoundingClientRect();
          const nx = Math.max(-0.5, Math.min(0.5, (e.clientX - heroRect.left) / heroRect.width - 0.5));
          const ny = Math.max(-0.5, Math.min(0.5, (e.clientY - heroRect.top) / heroRect.height - 0.5));
          targetX = nx * 9;
          targetY = -ny * 6;
          rig.style.setProperty("--sx", `${((nx + 0.5) * 100).toFixed(1)}%`);
          rig.style.setProperty("--sy", `${((ny + 0.5) * 100).toFixed(1)}%`);
          if (floor) floor.style.setProperty("--fx", `${(-nx * 36).toFixed(1)}px`);
          rig.classList.add("is-orbiting");
          if (rafId === null) rafId = requestAnimationFrame(animateRig);
        },
        { passive: true, signal }
      );

      heroSection.addEventListener(
        "pointerleave",
        () => {
          heroRect = null;
          if (window.innerWidth <= 1120) return;
          targetX = REST_X;
          targetY = REST_Y;
          if (floor) floor.style.setProperty("--fx", "0px");
          if (rafId === null) rafId = requestAnimationFrame(animateRig);
        },
        { signal }
      );

      window.addEventListener("resize", invalidateHeroRect, { passive: true, signal });
      window.addEventListener("scroll", () => { heroRect = null; }, { passive: true, signal });
      document.addEventListener(
        "visibilitychange",
        () => {
          if (document.hidden) stopRigLoop();
        },
        { signal }
      );
    }

    // 0B. Tactile, rAF-throttled 3D card tilt + dynamic directional shadow & specular sheen
    const tiltTargets = document.querySelectorAll(
      ".bento-grid .surface, .kpi-card, .step-item, .stack-group, .preview-stage, .arch-diagram-card"
    );
    const rectResetters = [];

    function invalidateCardRects() {
      for (let i = 0; i < rectResetters.length; i += 1) {
        rectResetters[i]();
      }
    }

    window.addEventListener("scroll", invalidateCardRects, { passive: true, signal });
    window.addEventListener("resize", invalidateCardRects, { passive: true, signal });

    tiltTargets.forEach((card) => {
      card.classList.add("is-3d-tilt");
      const isLargeStage =
        card.classList.contains("preview-stage") ||
        card.classList.contains("arch-diagram-card");
      const maxAngle = isLargeStage ? 1.4 : 3.8;
      const liftPx = isLargeStage ? 2 : 4;
      let cardRect = null;
      let pendingRaf = null;
      let lastX = 0;
      let lastY = 0;

      rectResetters.push(() => {
        cardRect = null;
      });

      function cancelCardRaf() {
        if (pendingRaf !== null) {
          cancelAnimationFrame(pendingRaf);
          pendingRaf = null;
        }
      }

      activeCancels.add(cancelCardRaf);

      function applyTilt() {
        pendingRaf = null;
        if (!cardRect || !cardRect.width || !cardRect.height) return;
        const px = Math.max(0, Math.min(1, (lastX - cardRect.left) / cardRect.width));
        const py = Math.max(0, Math.min(1, (lastY - cardRect.top) / cardRect.height));
        const rx = (0.5 - py) * maxAngle * 2;
        const ry = (px - 0.5) * maxAngle * 2;
        const shx = (-ry * 2.4).toFixed(1);
        const shy = (16 + rx * 2.0).toFixed(1);
        card.style.setProperty("--mx", `${(px * 100).toFixed(1)}%`);
        card.style.setProperty("--my", `${(py * 100).toFixed(1)}%`);
        card.style.setProperty("--shx", `${shx}px`);
        card.style.setProperty("--shy", `${shy}px`);
        card.style.transform = `perspective(950px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) translateY(-${liftPx}px)`;
      }

      card.addEventListener(
        "pointerenter",
        (e) => {
          if (e.pointerType === "touch") return;
          cardRect = card.getBoundingClientRect();
          card.classList.add("is-tilting");
        },
        { signal }
      );

      card.addEventListener(
        "pointermove",
        (e) => {
          if (e.pointerType === "touch") return;
          if (!cardRect) cardRect = card.getBoundingClientRect();
          lastX = e.clientX;
          lastY = e.clientY;
          if (pendingRaf === null) {
            pendingRaf = requestAnimationFrame(applyTilt);
          }
        },
        { passive: true, signal }
      );

      card.addEventListener(
        "pointerleave",
        () => {
          cancelCardRaf();
          cardRect = null;
          card.classList.remove("is-tilting");
          card.style.transform = "";
          card.style.removeProperty("--shx");
          card.style.removeProperty("--shy");
        },
        { signal }
      );
    });

    // 0D. Interactive Pointer-Driven 3D Isometric Security Stack Orbit
    const isoStage = document.getElementById("iso-3d-stack");
    const isoPivot = isoStage ? isoStage.querySelector(".iso-pivot") : null;
    if (isoStage && isoPivot) {
      let isoRect = null;
      let isoRaf = null;
      let isoX = 0;
      let isoY = 0;

      rectResetters.push(() => {
        isoRect = null;
      });

      function cancelIsoRaf() {
        if (isoRaf !== null) {
          cancelAnimationFrame(isoRaf);
          isoRaf = null;
        }
      }

      activeCancels.add(cancelIsoRaf);

      function applyIsoOrbit() {
        isoRaf = null;
        if (!isoRect || !isoRect.width || !isoRect.height) return;
        const nx = Math.max(-0.5, Math.min(0.5, (isoX - isoRect.left) / isoRect.width - 0.5));
        const ny = Math.max(-0.5, Math.min(0.5, (isoY - isoRect.top) / isoRect.height - 0.5));
        const rotX = 54 - ny * 9;
        const rotZ = -31 + nx * 22;
        isoPivot.style.transform = `rotateX(${rotX.toFixed(2)}deg) rotateZ(${rotZ.toFixed(2)}deg)`;
      }

      isoStage.addEventListener(
        "pointerenter",
        (e) => {
          if (e.pointerType === "touch") return;
          isoRect = isoStage.getBoundingClientRect();
          isoPivot.classList.add("is-orbiting");
        },
        { signal }
      );

      isoStage.addEventListener(
        "pointermove",
        (e) => {
          if (e.pointerType === "touch") return;
          if (!isoRect) isoRect = isoStage.getBoundingClientRect();
          isoX = e.clientX;
          isoY = e.clientY;
          if (isoRaf === null) isoRaf = requestAnimationFrame(applyIsoOrbit);
        },
        { passive: true, signal }
      );

      isoStage.addEventListener(
        "pointerleave",
        () => {
          cancelIsoRaf();
          isoRect = null;
          isoPivot.classList.remove("is-orbiting");
          isoPivot.style.transform = "";
        },
        { signal }
      );
    }
  }

  /* ------------------------------------------------------------------------
     0C. Workflow Step -> 3D Isometric Security Stack Highlighting
     Works across pointer hover, keyboard focus, and click/tap on all devices
     ------------------------------------------------------------------------ */
  function initWorkflowStack() {
    const slabs = document.querySelectorAll(".iso-slab");
    const stepCards = document.querySelectorAll("[data-step-slab]");
    if (!slabs.length || !stepCards.length) return;

    let lockedStep = null;

    function highlightTarget(target, activeStepEl) {
      slabs.forEach((slab) => {
        const match = target === "all" || slab.dataset.slab === target;
        slab.classList.toggle("is-highlighted", match);
        slab.classList.toggle("is-dimmed", !match);
      });
      stepCards.forEach((s) => {
        s.classList.toggle("is-active-step", s === activeStepEl);
      });
    }

    function resetStack() {
      if (lockedStep) {
        highlightTarget(lockedStep.dataset.stepSlab, lockedStep);
        return;
      }
      slabs.forEach((slab) => {
        slab.classList.toggle("is-highlighted", slab.dataset.slab === "2");
        slab.classList.remove("is-dimmed");
      });
      stepCards.forEach((s) => s.classList.remove("is-active-step"));
    }

    stepCards.forEach((step) => {
      if (supportsHover) {
        step.addEventListener(
          "pointerenter",
          () => highlightTarget(step.dataset.stepSlab, step),
          { signal }
        );
        step.addEventListener("pointerleave", resetStack, { signal });
      }

      step.addEventListener(
        "focus",
        () => highlightTarget(step.dataset.stepSlab, step),
        { signal }
      );
      step.addEventListener("blur", resetStack, { signal });

      step.addEventListener(
        "click",
        () => {
          lockedStep = lockedStep === step ? null : step;
          resetStack();
        },
        { signal }
      );

      step.addEventListener(
        "keydown",
        (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            lockedStep = lockedStep === step ? null : step;
            resetStack();
          }
        },
        { signal }
      );
    });
  }

  /* ------------------------------------------------------------------------
     0E. Interactive Hero Threat Console (Verified Sample A & Sample B)
     ------------------------------------------------------------------------ */
  const CONSOLE_SAMPLES = {
    suspicious: {
      subject: "Urgent SBI Account Verification Required",
      sender: "SBI Support <security@fake-sbi-example.invalid>",
      m1Badge: "Spam-like",
      m1Score: "72.41%",
      m1Pct: 72.41,
      m1Alert: true,
      m2Badge: "Phishing / Scam",
      m2Score: "0.9710",
      m2Pct: 97.1,
      m2Alert: true,
      heurBadge: "4 Warnings",
      heurAlert: true,
      chips: [
        "Fake SBI Brand Domain",
        "Raw IP Link (198.51.100.25)",
        "Risky Words: login, verify",
        "Unencrypted HTTP Link",
      ],
    },
    benign: {
      subject: "Meeting Schedule for Tomorrow",
      sender: "manager@example.com",
      m1Badge: "Looks Normal",
      m1Score: "49.98%",
      m1Pct: 49.98,
      m1Alert: false,
      m2Badge: "Looks Safe",
      m2Score: "0.0151",
      m2Pct: 1.51,
      m2Alert: false,
      heurBadge: "0 Warnings",
      heurAlert: false,
      chips: [
        "Sender Looks Normal",
        "No Fake Brand Found",
        "No Risky Links",
      ],
    },
  };

  function triggerPop(el, className = "is-popped") {
    if (reducedMotion || !el) return;
    el.classList.remove(className);
    // Force clean restart of spring pop animation
    void el.offsetWidth;
    el.classList.add(className);
    el.addEventListener(
      "animationend",
      () => el.classList.remove(className),
      { once: true }
    );
  }

  function initHeroConsole() {
    const tabs = document.querySelectorAll("[data-console-sample]");
    const subjectEl = document.getElementById("console-subject");
    const senderEl = document.getElementById("console-sender");
    const m1Badge = document.getElementById("console-m1-badge");
    const m1Score = document.getElementById("console-m1-score");
    const m1Bar = document.getElementById("console-m1-bar");
    const m2Badge = document.getElementById("console-m2-badge");
    const m2Score = document.getElementById("console-m2-score");
    const m2Bar = document.getElementById("console-m2-bar");
    const heurBadge = document.getElementById("console-heur-badge");
    const heurChips = document.getElementById("console-heur-chips");
    const signalCards = document.querySelectorAll(".console-chassis .signal-card");
    if (!tabs.length || !subjectEl) return;

    function setBadge(el, text, isAlert) {
      el.textContent = text;
      el.classList.toggle("is-alert", isAlert);
      el.classList.toggle("is-safe", !isAlert);
    }

    function setBar(el, pct, isAlert) {
      el.style.width = `${pct}%`;
      el.classList.toggle("is-alert", isAlert);
      el.classList.toggle("is-safe", !isAlert);
    }

    function renderSample(key) {
      const data = CONSOLE_SAMPLES[key];
      if (!data) return;
      subjectEl.textContent = data.subject;
      senderEl.textContent = data.sender;
      setBadge(m1Badge, data.m1Badge, data.m1Alert);
      m1Score.textContent = data.m1Score;
      setBar(m1Bar, data.m1Pct, data.m1Alert);
      setBadge(m2Badge, data.m2Badge, data.m2Alert);
      m2Score.textContent = data.m2Score;
      setBar(m2Bar, data.m2Pct, data.m2Alert);
      setBadge(heurBadge, data.heurBadge, data.heurAlert);
      heurChips.innerHTML = "";
      data.chips.forEach((label) => {
        const chip = document.createElement("span");
        chip.className = `h-chip ${data.heurAlert ? "is-alert" : "is-safe"}`;
        chip.textContent = label;
        heurChips.appendChild(chip);
      });
      signalCards.forEach((card) => triggerPop(card, "is-signal-pop"));
    }

    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const key = tab.dataset.consoleSample;
        tabs.forEach((t) => {
          const hit = t === tab;
          t.classList.toggle("is-active", hit);
          t.setAttribute("aria-selected", String(hit));
        });
        triggerPop(tab);
        renderSample(key);
      });
    });
  }

  /* ------------------------------------------------------------------------
     0F. Interactive Offline Email Safety Checker Prototype
     Runs real static link/sender/brand checks offline in-browser; uses exact
     verified outputs for the two reference presets and lightweight scoring
     for custom user-entered emails.
     ------------------------------------------------------------------------ */
  const ANALYZER_PRESETS = {
    sbi: {
      subject: "Urgent SBI Account Verification Required",
      sender: "SBI Support <security@fake-sbi-example.invalid>",
      body: "Your SBI account will be suspended today. Verify your account immediately using http://198.51.100.25/verify-sbi-login or your account access may be restricted.",
      verifiedM1: { score: 0.7241, alert: true },
      verifiedM2: { score: 0.971, alert: true },
    },
    prize: {
      subject: "Congratulations! Claim Your Free Cash Reward Now",
      sender: "Rewards Desk <winner@free-prize-claim.example>",
      body: "You have been selected to claim a free gift voucher! Click https://bit.ly/claim-free-prize-now and confirm your password and account details within 24 hours.",
    },
    meeting: {
      subject: "Meeting Schedule for Tomorrow",
      sender: "manager@example.com",
      body: "Hello team, our regular project meeting is scheduled for tomorrow at 10 AM. Please review the agenda before the meeting. Thank you.",
      verifiedM1: { score: 0.4998, alert: false },
      verifiedM2: { score: 0.0151, alert: false },
    },
  };

  const TRUSTED_BRANDS = {
    SBI: {
      aliases: ["sbi", "state bank of india"],
      domains: [
        "onlinesbi.sbi",
        "bank.sbi",
        "sbi.bank.in",
        "corp.sbi.bank.in",
        "retail.onlinesbi.sbi",
        "onlinesbi.sbi.bank.in",
      ],
    },
    PayPal: { aliases: ["paypal"], domains: ["paypal.com"] },
    Amazon: { aliases: ["amazon"], domains: ["amazon.com", "amazon.in"] },
    Microsoft: { aliases: ["microsoft"], domains: ["microsoft.com", "live.com", "outlook.com"] },
    Google: { aliases: ["google"], domains: ["google.com"] },
  };

  const URL_SHORTENERS = new Set([
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "is.gd",
    "ow.ly",
    "buff.ly",
    "cutt.ly",
    "shorturl.at",
  ]);

  const URL_LURE_WORDS = [
    "login",
    "verify",
    "secure",
    "account",
    "password",
    "update",
    "confirm",
    "banking",
    "signin",
    "suspended",
    "claim",
    "prize",
  ];

  const SPAM_TERMS = [
    "free",
    "winner",
    "prize",
    "reward",
    "voucher",
    "congratulations",
    "claim",
    "urgent",
    "click",
    "offer",
    "limited",
    "cash",
    "bonus",
  ];

  const PHISH_TERMS = [
    "verify",
    "suspended",
    "blocked",
    "immediately",
    "password",
    "account",
    "restricted",
    "confirm",
    "login",
    "bank",
    "security",
    "expired",
    "unusual",
    "credential",
    "urgent",
  ];

  function domainMatches(domain, trusted) {
    const d = domain.toLowerCase().replace(/^\.+|\.+$/g, "");
    const t = trusted.toLowerCase().replace(/^\.+|\.+$/g, "");
    return d === t || d.endsWith(`.${t}`);
  }

  function runOfflineHeuristics(subject, sender, body) {
    const warnings = [];
    const trimmedSender = (sender || "").trim();

    // Parse "Display Name <email@domain>" or plain "email@domain"
    let displayName = "";
    let email = "";
    const angleMatch = trimmedSender.match(/^(.*?)<([^>]+)>$/);
    if (angleMatch) {
      displayName = angleMatch[1].replace(/^["'\s]+|["'\s]+$/g, "");
      email = angleMatch[2].trim();
    } else if (trimmedSender.includes("@")) {
      email = trimmedSender;
    }

    const domain = email.includes("@") ? email.split("@").pop().toLowerCase().trim() : "";

    if (trimmedSender && !email) {
      warnings.push("Sender field does not contain a valid email address format.");
    }

    // Brand impersonation check
    if (displayName && domain) {
      const lowerDisplay = displayName.toLowerCase();
      Object.entries(TRUSTED_BRANDS).forEach(([brand, cfg]) => {
        const mentioned = cfg.aliases.some((alias) =>
          new RegExp(`\\b${alias.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i").test(lowerDisplay)
        );
        if (mentioned) {
          const trusted = cfg.domains.some((td) => domainMatches(domain, td));
          if (!trusted) {
            warnings.push(
              `Possible ${brand} brand impersonation: sender domain '${domain}' is not in the trusted ${brand} domains.`
            );
          }
        }
      });
    }

    // Static URL extraction & checks (strictly offline, never opens URLs)
    const combined = `${subject || ""} ${body || ""}`;
    const urlMatches = combined.match(/https?:\/\/[^\s<>"')]+/gi) || [];
    const seenUrls = new Set();

    urlMatches.forEach((rawUrl) => {
      const cleanUrl = rawUrl.replace(/[.,;!?]+$/, "");
      if (seenUrls.has(cleanUrl)) return;
      seenUrls.add(cleanUrl);

      try {
        const parsed = new URL(cleanUrl);
        const host = parsed.hostname.toLowerCase();
        const pathAndQuery = `${parsed.pathname}${parsed.search}`.toLowerCase();

        if (/^\d{1,3}(\.\d{1,3}){3}$/.test(host)) {
          warnings.push(`Raw IP-based link detected (${host}) instead of a standard website name.`);
        }
        if (URL_SHORTENERS.has(host)) {
          warnings.push(`Link shortener detected (${host}), which hides the final destination.`);
        }
        if (host.includes("xn--")) {
          warnings.push(`Deceptive Punycode domain detected (${host}).`);
        }
        const matchedWords = URL_LURE_WORDS.filter((w) => pathAndQuery.includes(w));
        if (matchedWords.length) {
          warnings.push(`Suspicious link words found: ${matchedWords.join(", ")}.`);
        }
        if (parsed.protocol === "http:") {
          warnings.push("Unencrypted HTTP link: does not use HTTPS security.");
        }
        if (cleanUrl.length > 100) {
          warnings.push("Unusually long link with hidden or complex parameters.");
        }
      } catch (_err) {
        warnings.push("Malformed link structure detected in the email body.");
      }
    });

    return warnings;
  }

  function scorePrototypeText(subject, body, warningsCount) {
    const text = `${subject} ${body}`.toLowerCase();
    const spamHits = SPAM_TERMS.filter((w) => text.includes(w)).length;
    const phishHits = PHISH_TERMS.filter((w) => text.includes(w)).length;
    const hasUrl = /https?:\/\//i.test(text);

    const m1Score = Math.min(0.95, 0.14 + spamHits * 0.14 + (hasUrl ? 0.12 : 0) + (text.includes("!") ? 0.08 : 0));
    const m2Score = Math.min(
      0.98,
      0.04 + phishHits * 0.15 + (hasUrl ? 0.18 : 0) + Math.min(warningsCount, 4) * 0.08
    );
    return {
      m1: { score: m1Score, alert: m1Score >= 0.5 },
      m2: { score: m2Score, alert: m2Score >= 0.6353 },
    };
  }

  function initInteractiveAnalyzer() {
    const form = document.getElementById("analyzer-form");
    const subjectInput = document.getElementById("input-subject");
    const senderInput = document.getElementById("input-sender");
    const bodyInput = document.getElementById("input-body");
    const clearBtn = document.getElementById("analyze-clear-btn");
    const presetBtns = document.querySelectorAll("[data-preset]");

    const headlineEl = document.getElementById("res-headline");
    const warningPill = document.getElementById("res-warning-pill");
    const m1Badge = document.getElementById("res-m1-badge");
    const m1ScoreEl = document.getElementById("res-m1-score");
    const m1Note = document.getElementById("res-m1-note");
    const m1Bar = document.getElementById("res-m1-bar");
    const m2Badge = document.getElementById("res-m2-badge");
    const m2ScoreEl = document.getElementById("res-m2-score");
    const m2Note = document.getElementById("res-m2-note");
    const m2Bar = document.getElementById("res-m2-bar");
    const heurBadge = document.getElementById("res-heur-badge");
    const warningsList = document.getElementById("res-warnings-list");
    const resultCards = document.querySelectorAll("#analyzer-results .signal-card");

    if (!form || !subjectInput || !headlineEl) return;

    function setStateBadge(el, text, isAlert) {
      el.textContent = text;
      el.classList.toggle("is-alert", isAlert);
      el.classList.toggle("is-safe", !isAlert);
    }

    function setStateBar(el, pct, isAlert) {
      el.style.width = `${Math.max(2, Math.min(100, pct))}%`;
      el.classList.toggle("is-alert", isAlert);
      el.classList.toggle("is-safe", !isAlert);
    }

    function runAnalysis() {
      const subject = subjectInput.value.trim();
      const sender = senderInput.value.trim();
      const body = bodyInput.value.trim();

      if (!subject && !body) {
        headlineEl.textContent = "Enter an email subject or message to check";
        setStateBadge(warningPill, "Waiting", false);
        setStateBadge(m1Badge, "No Input", false);
        m1ScoreEl.textContent = "—";
        m1Note.textContent = "Add email text to run the check";
        setStateBar(m1Bar, 2, false);
        setStateBadge(m2Badge, "No Input", false);
        m2ScoreEl.textContent = "—";
        m2Note.textContent = "Alert limit: 0.6353";
        setStateBar(m2Bar, 2, false);
        setStateBadge(heurBadge, "0 Flags", false);
        warningsList.innerHTML =
          '<li class="is-safe">Pick one of the quick examples or paste an email to start checking.</li>';
        return;
      }

      const warnings = runOfflineHeuristics(subject, sender, body);

      // Use exact verified ML outputs when input matches a reference preset
      let scores = null;
      Object.values(ANALYZER_PRESETS).forEach((p) => {
        if (
          p.verifiedM1 &&
          subject === p.subject &&
          body === p.body
        ) {
          scores = { m1: p.verifiedM1, m2: p.verifiedM2 };
        }
      });
      if (!scores) {
        scores = scorePrototypeText(subject, body, warnings.length);
      }

      const m1Pct = scores.m1.score * 100;
      const m2Pct = scores.m2.score * 100;
      const anyAlert = scores.m1.alert || scores.m2.alert || warnings.length > 0;

      if (warnings.length >= 2 || (scores.m2.alert && warnings.length >= 1)) {
        headlineEl.textContent = "High Caution — Multiple Warning Signals";
      } else if (anyAlert) {
        headlineEl.textContent = "Review Carefully — Suspicious Pattern Found";
      } else {
        headlineEl.textContent = "Looks Safe — No Major Warning Signals";
      }

      setStateBadge(
        warningPill,
        `${warnings.length} ${warnings.length === 1 ? "Warning" : "Warnings"}`,
        warnings.length > 0
      );

      setStateBadge(m1Badge, scores.m1.alert ? "Spam-like" : "Looks Normal", scores.m1.alert);
      m1ScoreEl.textContent = `${m1Pct.toFixed(2)}%`;
      m1Note.textContent = scores.m1.alert
        ? "Resembles bulk spam language"
        : "Does not resemble typical bulk spam";
      setStateBar(m1Bar, m1Pct, scores.m1.alert);

      setStateBadge(
        m2Badge,
        scores.m2.alert ? "Phishing / Malicious" : "Benign",
        scores.m2.alert
      );
      m2ScoreEl.textContent = scores.m2.score.toFixed(4);
      m2Note.textContent = scores.m2.alert
        ? "Above 0.6353 alert threshold"
        : "Safely below 0.6353 threshold";
      setStateBar(m2Bar, m2Pct, scores.m2.alert);

      setStateBadge(
        heurBadge,
        `${warnings.length} ${warnings.length === 1 ? "Flag" : "Flags"}`,
        warnings.length > 0
      );

      warningsList.innerHTML = "";
      if (warnings.length) {
        warnings.forEach((msg) => {
          const li = document.createElement("li");
          li.className = "is-alert";
          li.textContent = msg;
          warningsList.appendChild(li);
        });
      } else {
        const li = document.createElement("li");
        li.className = "is-safe";
        li.textContent = "No fake brand domains, sender anomalies, or suspicious links detected.";
        warningsList.appendChild(li);
      }

      resultCards.forEach((card) => triggerPop(card, "is-signal-pop"));
    }

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = ANALYZER_PRESETS[btn.dataset.preset];
        if (!preset) return;
        presetBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        subjectInput.value = preset.subject;
        senderInput.value = preset.sender;
        bodyInput.value = preset.body;
        triggerPop(btn);
        runAnalysis();
      });
    });

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      runAnalysis();
    });

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        presetBtns.forEach((b) => b.classList.remove("is-active"));
        subjectInput.value = "";
        senderInput.value = "";
        bodyInput.value = "";
        runAnalysis();
        subjectInput.focus();
      });
    }
  }

  /* ------------------------------------------------------------------------
     1. Subtle Ripple & Spring Pop-Up Feedback on Interactive Buttons
     ------------------------------------------------------------------------ */
  function initRipples() {
    if (reducedMotion) return;
    document.querySelectorAll(".btn, .icon-btn").forEach((el) => {
      el.addEventListener("pointerdown", (e) => {
        const rect = el.getBoundingClientRect();
        const size = Math.max(rect.width, rect.height);
        const dot = document.createElement("span");
        dot.className = "ripple";
        dot.style.width = `${size}px`;
        dot.style.height = `${size}px`;
        dot.style.left = `${e.clientX - rect.left - size / 2}px`;
        dot.style.top = `${e.clientY - rect.top - size / 2}px`;
        el.appendChild(dot);
        dot.addEventListener("animationend", () => dot.remove(), { once: true });
      });
      el.addEventListener("click", () => triggerPop(el));
    });
  }

  /* ------------------------------------------------------------------------
     2. Smooth Scroll Reveal
     ------------------------------------------------------------------------ */
  function initScrollReveal() {
    const items = document.querySelectorAll(".reveal");
    if (!items.length) return;

    if (reducedMotion || !("IntersectionObserver" in window)) {
      items.forEach((el) => el.classList.add("is-visible"));
      return;
    }

    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            obs.unobserve(entry.target);
          }
        });
      },
      { rootMargin: "0px 0px -6% 0px", threshold: 0.08 }
    );

    items.forEach((el) => obs.observe(el));
  }

  /* ------------------------------------------------------------------------
     3. Active Navigation Scroll-Spy & Sliding Indicator
     ------------------------------------------------------------------------ */
  function initScrollSpy() {
    const nav = document.querySelector(".desktop-nav");
    const links = Array.from(document.querySelectorAll(".desktop-nav .nav-link"));
    const indicator = document.querySelector(".nav-indicator");
    if (!nav || !links.length || !indicator) return;

    const sections = links
      .map((l) => document.getElementById(l.dataset.section))
      .filter(Boolean);

    function setActive(id) {
      let current = null;
      links.forEach((l) => {
        const hit = l.dataset.section === id;
        l.classList.toggle("is-active", hit);
        if (hit) current = l;
      });

      if (current && nav.offsetParent !== null) {
        const navBox = nav.getBoundingClientRect();
        const linkBox = current.getBoundingClientRect();
        indicator.style.width = `${linkBox.width - 14}px`;
        indicator.style.transform = `translateX(${linkBox.left - navBox.left + 7}px)`;
        indicator.style.opacity = "1";
      } else {
        indicator.style.opacity = "0";
      }
    }

    const obs = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible.length) setActive(visible[0].target.id);
      },
      { rootMargin: "-22% 0px -58% 0px", threshold: [0.1, 0.35, 0.65] }
    );

    sections.forEach((s) => obs.observe(s));

    window.addEventListener(
      "resize",
      () => {
        const active = links.find((l) => l.classList.contains("is-active"));
        if (active) setActive(active.dataset.section);
      },
      { passive: true, signal }
    );

    window.addEventListener(
      "scroll",
      () => {
        if (window.scrollY < 100) setActive(null);
      },
      { passive: true, signal }
    );
  }

  /* ------------------------------------------------------------------------
     4. Mobile Slide-In Navigation Drawer
     ------------------------------------------------------------------------ */
  function initMobileDrawer() {
    const openBtn = document.getElementById("mobile-menu-open");
    const closeBtn = document.getElementById("mobile-menu-close");
    const drawer = document.getElementById("mobile-drawer");
    const backdrop = document.getElementById("drawer-backdrop");
    if (!openBtn || !closeBtn || !drawer || !backdrop) return;

    function open() {
      backdrop.hidden = false;
      requestAnimationFrame(() => {
        backdrop.classList.add("is-open");
        drawer.classList.add("is-open");
      });
      drawer.setAttribute("aria-hidden", "false");
      openBtn.setAttribute("aria-expanded", "true");
      document.body.style.overflow = "hidden";
      closeBtn.focus();
    }

    function close() {
      backdrop.classList.remove("is-open");
      drawer.classList.remove("is-open");
      drawer.setAttribute("aria-hidden", "true");
      openBtn.setAttribute("aria-expanded", "false");
      document.body.style.overflow = "";
      setTimeout(() => {
        if (!drawer.classList.contains("is-open")) backdrop.hidden = true;
      }, 240);
      openBtn.focus();
    }

    openBtn.addEventListener("click", open);
    closeBtn.addEventListener("click", close);
    backdrop.addEventListener("click", close);
    drawer.querySelectorAll(".drawer-link").forEach((l) => l.addEventListener("click", close));

    document.addEventListener(
      "keydown",
      (e) => {
        if (e.key === "Escape" && drawer.classList.contains("is-open")) close();
      },
      { signal }
    );

    window.addEventListener(
      "resize",
      () => {
        if (window.innerWidth > 860 && drawer.classList.contains("is-open")) close();
      },
      { passive: true, signal }
    );
  }

  /* ------------------------------------------------------------------------
     5. Interactive Architecture Inspector
     ------------------------------------------------------------------------ */
  const ARCH_INFO = {
    input: {
      badge: "INPUT",
      scope: "Subject · Sender · Body",
      title: "Structured Email Ingestion",
      desc: "Captures email subject, sender address, and body text locally in the Streamlit dashboard or interactive CLI. Empty inputs short-circuit safely before model scoring.",
      facts: [
        ["Execution Mode", "100% local & offline"],
        ["Outbound Requests", "None"],
      ],
    },
    model1: {
      badge: "MODEL 1",
      scope: "SpamAssassin Corpus",
      title: "SpamAssassin TF-IDF + Logistic Regression",
      desc: "Trained on 3,000 parsed Apache SpamAssassin emails with stop-word removal disabled to preserve negation cues. Selected over Multinomial Naive Bayes.",
      facts: [
        ["Held-Out Test F1", "0.9744 (600 emails)"],
        ["False Positives", "0"],
      ],
    },
    out1: {
      badge: "SIGNAL 1",
      scope: "Independent Panel",
      title: "General Spam Signal",
      desc: "Reports Legitimate-like vs. Spam-like classification alongside Model 1's raw spam-trained score, kept strictly separate from Model 2.",
      facts: [
        ["Calibration", "Uncalibrated raw score"],
        ["Blended With Model 2", "Never"],
      ],
    },
    model2: {
      badge: "MODEL 2",
      scope: "Subject + Body Only",
      title: "MeAJOR Phishing/Malicious Detector",
      desc: "Applies placeholder-aware text normalization and evaluates the email with a TF-IDF + Logistic Regression classifier trained on TREC5 using the locked 0.6353 validation threshold from TREC6.",
      facts: [
        ["Score Interpretation", "Uncalibrated output"],
        ["Merged With Model 1", "Never"],
      ],
    },
    out2: {
      badge: "SIGNAL 2",
      scope: "Locked TREC6 Threshold",
      title: "Phishing / Malicious Classification",
      desc: "Classifies Benign vs. Phishing / Malicious at threshold 0.6353 and highlights top matched TF-IDF text features. Explicitly notes MeAJOR includes general spam/scam alongside phishing.",
      facts: [
        ["Unseen TREC7 PR-AUC", "0.9384 (43,204 emails)"],
        ["Near-Dup Sensitivity", "0.8326 F1 (-0.0004)"],
      ],
    },
    security: {
      badge: "HEURISTICS",
      scope: "Deterministic Static Rules",
      title: "Offline Security Analyzer",
      desc: "Examines RFC 2822 sender headers, configurable brand-to-domain allowlists (SBI reference configuration), and URL syntax for IP hosts, shorteners, Punycode, keywords, and insecure HTTP.",
      facts: [
        ["URL Network Access", "0 calls (text-only)"],
        ["Brand Matching", "Exact & subdomain allowlist"],
      ],
    },
    out3: {
      badge: "SIGNAL 3",
      scope: "Explainable Triage",
      title: "Actionable Risk Indicators",
      desc: "Produces separate warning counts and human-readable explanations across sender anomalies, brand impersonation mismatches, and per-URL indicators.",
      facts: [
        ["Output Role", "Decision-support signals"],
        ["Dependencies", "Independent of ML models"],
      ],
    },
    ui: {
      badge: "PRESENTATION",
      scope: "Fault-Isolated Output",
      title: "CLI & Streamlit Dashboard",
      desc: "Displays Model 1, Model 2, and Heuristic Security Analysis in three separate sections with graceful error isolation and live session scan history in Streamlit.",
      facts: [
        ["Automated Tests", "24 / 24 passing"],
        ["UI Coverage", "CLI + Streamlit AppTest"],
      ],
    },
  };

  function initArchitecture() {
    const nodes = document.querySelectorAll(".arch-node");
    const badge = document.getElementById("arch-badge");
    const scope = document.getElementById("arch-scope");
    const title = document.getElementById("arch-title");
    const desc = document.getElementById("arch-desc");
    const facts = document.getElementById("arch-facts");
    if (!nodes.length || !badge) return;

    function select(node) {
      const info = ARCH_INFO[node.dataset.node];
      if (!info) return;
      nodes.forEach((n) => n.classList.remove("is-selected"));
      node.classList.add("is-selected");
      badge.textContent = info.badge;
      scope.textContent = info.scope;
      title.textContent = info.title;
      desc.textContent = info.desc;
      facts.innerHTML = "";
      info.facts.forEach(([k, v]) => {
        const row = document.createElement("div");
        const s = document.createElement("span");
        s.textContent = k;
        const b = document.createElement("strong");
        b.textContent = v;
        row.append(s, b);
        facts.appendChild(row);
      });
    }

    nodes.forEach((n) => {
      n.addEventListener("click", () => select(n));
      n.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          select(n);
        }
      });
    });
  }

  /* ------------------------------------------------------------------------
     6. Interactive Dashboard Preview Switcher & Lightbox
     ------------------------------------------------------------------------ */
  const SHOTS = [
    {
      src: "screenshots/dashboard_overview.png",
      title: "1. Simple Email Input & Overview",
      caption:
        "Paste an email's subject, sender, and message into the clean local dashboard with live session scan tracking.",
      alt: "Local dashboard landing view showing model status sidebar and email check form",
    },
    {
      src: "screenshots/suspicious_analysis.png",
      title: "2. Dual AI Analysis Results",
      caption:
        "Displays separate Spam Filter (72.41%) and Phishing AI (0.9710 vs. 0.6353 limit) results with the risky phrases that triggered the alert.",
      alt: "Local dashboard showing separate Spam Filter and Phishing AI results",
    },
    {
      src: "screenshots/security_analysis.png",
      title: "3. Brand, Link Warnings & Scan History",
      caption:
        "Flags fake SBI brand impersonation, raw IP links, suspicious keywords, and unencrypted HTTP alongside Recent Scan History.",
      alt: "Local dashboard showing brand impersonation alert, three link warnings, and Recent Scan History",
    },
  ];

  function initPreviewAndLightbox() {
    const mainImg = document.getElementById("preview-main-img");
    const previewTitle = document.getElementById("preview-title");
    const previewZoomBtn = document.getElementById("preview-zoom-btn");
    const previewImgTrigger = document.getElementById("preview-img-trigger");
    const railCards = document.querySelectorAll("[data-preview-index]");

    const modal = document.getElementById("lightbox");
    const backdrop = document.getElementById("lightbox-backdrop");
    const lbImg = document.getElementById("lightbox-img");
    const lbTitle = document.getElementById("lightbox-title");
    const lbCaption = document.getElementById("lightbox-caption");
    const lbCounter = document.getElementById("lightbox-counter");
    const lbPrev = document.getElementById("lightbox-prev");
    const lbNext = document.getElementById("lightbox-next");
    const lbClose = document.getElementById("lightbox-close");

    let activePreview = 0;
    let lbIndex = 0;
    let lastTrigger = null;

    function setPreview(idx) {
      activePreview = (idx + SHOTS.length) % SHOTS.length;
      const item = SHOTS[activePreview];
      if (mainImg) {
        mainImg.src = item.src;
        mainImg.alt = item.alt;
      }
      if (previewTitle) previewTitle.textContent = item.title;
      railCards.forEach((c) => {
        const hit = Number(c.dataset.previewIndex) === activePreview;
        c.classList.toggle("is-active", hit);
        c.setAttribute("aria-selected", String(hit));
      });
    }

    railCards.forEach((c) => {
      c.addEventListener("click", () => {
        setPreview(Number(c.dataset.previewIndex) || 0);
        triggerPop(c);
      });
    });

    function renderLightbox(idx) {
      lbIndex = (idx + SHOTS.length) % SHOTS.length;
      const item = SHOTS[lbIndex];
      lbImg.src = item.src;
      lbImg.alt = item.alt;
      lbTitle.textContent = item.title;
      lbCaption.textContent = item.caption;
      lbCounter.textContent = `${lbIndex + 1} / ${SHOTS.length}`;
    }

    function openLightbox(idx, trigger) {
      if (!modal) return;
      lastTrigger = trigger || null;
      renderLightbox(idx);
      modal.hidden = false;
      requestAnimationFrame(() => modal.classList.add("is-open"));
      document.body.style.overflow = "hidden";
      lbClose.focus();
    }

    function closeLightbox() {
      if (!modal) return;
      modal.classList.remove("is-open");
      document.body.style.overflow = "";
      setTimeout(() => {
        if (!modal.classList.contains("is-open")) modal.hidden = true;
      }, 200);
      if (lastTrigger) lastTrigger.focus();
    }

    document.querySelectorAll("[data-lightbox-index]").forEach((btn) => {
      btn.addEventListener("click", () => {
        openLightbox(Number(btn.dataset.lightboxIndex) || 0, btn);
      });
    });

    if (previewZoomBtn) {
      previewZoomBtn.addEventListener("click", () => openLightbox(activePreview, previewZoomBtn));
    }
    if (previewImgTrigger) {
      previewImgTrigger.addEventListener("click", () => openLightbox(activePreview, previewImgTrigger));
    }
    if (lbPrev) lbPrev.addEventListener("click", () => renderLightbox(lbIndex - 1));
    if (lbNext) lbNext.addEventListener("click", () => renderLightbox(lbIndex + 1));
    if (lbClose) lbClose.addEventListener("click", closeLightbox);
    if (backdrop) backdrop.addEventListener("click", closeLightbox);

    document.addEventListener(
      "keydown",
      (e) => {
        if (!modal || modal.hidden) return;
        if (e.key === "Escape") closeLightbox();
        else if (e.key === "ArrowLeft") renderLightbox(lbIndex - 1);
        else if (e.key === "ArrowRight") renderLightbox(lbIndex + 1);
      },
      { signal }
    );
  }

  /* ------------------------------------------------------------------------
     7. Model Performance Tabs
     ------------------------------------------------------------------------ */
  function initPerfTabs() {
    const tabs = document.querySelectorAll("[data-perf-tab]");
    const p2 = document.getElementById("perf-model2");
    const p1 = document.getElementById("perf-model1");
    if (!tabs.length || !p2 || !p1) return;

    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.perfTab;
        tabs.forEach((t) => {
          const hit = t === tab;
          t.classList.toggle("is-active", hit);
          t.setAttribute("aria-selected", String(hit));
        });
        triggerPop(tab);
        p2.hidden = target !== "model2";
        p1.hidden = target !== "model1";
      });
    });
  }

  /* ------------------------------------------------------------------------
     8. Back to Top
     ------------------------------------------------------------------------ */
  function initBackToTop() {
    const btn = document.getElementById("back-to-top");
    if (!btn) return;
    const onScroll = () => btn.classList.toggle("is-visible", window.scrollY > 360);
    window.addEventListener("scroll", onScroll, { passive: true, signal });
    onScroll();
    btn.addEventListener("click", () => {
      window.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    init3DEngine();
    initWorkflowStack();
    initHeroConsole();
    initInteractiveAnalyzer();
    initRipples();
    initScrollReveal();
    initScrollSpy();
    initMobileDrawer();
    initArchitecture();
    initPreviewAndLightbox();
    initPerfTabs();
    initBackToTop();
  });
})();
