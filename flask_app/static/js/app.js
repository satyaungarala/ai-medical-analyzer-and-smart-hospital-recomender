// Interactive UI helpers for OrganPredict Flask app
document.addEventListener("DOMContentLoaded", () => {
  const modeCards = document.querySelectorAll(".mode-card");
  const workflowSection = document.getElementById("workflow-section");
  const modeCaveatBox = document.getElementById("mode-caveat-box");

  const caveats = {
    referral:
      "Leakage-Free Referral Mode: excludes approached, authorized, ABO_BloodType, ABO_Rh, Procured_Year, time_procured, and all 8 outcome_* columns.",
    workflow:
      "Post-Approach / Authorization Workflow Mode: adds approached, authorized, ABO_BloodType, ABO_Rh, and timing intervals. Remember: in ORCHID, 0/121,112 unauthorized referrals are procured — do not use for early screening."
  };

  function getSelectedMode() {
    const checked = document.querySelector('input[name="mode"]:checked');
    return checked ? checked.value : "referral";
  }

  function syncModeUI() {
    if (!workflowSection) return;
    const mode = getSelectedMode();
    modeCards.forEach((card) => {
      const inp = card.querySelector('input[name="mode"]');
      card.classList.toggle("active", inp && inp.value === mode);
    });
    if (mode === "workflow") {
      workflowSection.classList.remove("hidden");
    } else {
      workflowSection.classList.add("hidden");
    }
    if (modeCaveatBox) {
      modeCaveatBox.textContent = caveats[mode] || "";
      modeCaveatBox.classList.toggle("callout-warn", mode === "workflow");
      modeCaveatBox.classList.toggle("callout-info", mode !== "workflow");
    }
  }

  modeCards.forEach((card) => {
    card.addEventListener("click", () => {
      const inp = card.querySelector('input[name="mode"]');
      if (inp) {
        inp.checked = true;
        syncModeUI();
      }
    });
  });
  syncModeUI();

  // Sample profile auto-fill buttons
  document.querySelectorAll("[data-sample-key]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const mode = getSelectedMode();
      const key = btn.dataset.sampleKey;
      try {
        const resp = await fetch(`/api/sample/${mode}/${key}`);
        if (!resp.ok) throw new Error("Sample unavailable");
        const data = await resp.json();
        const vals = data.values || {};
        Object.entries(vals).forEach(([k, v]) => {
          const el = document.querySelector(`[name="${k}"]`);
          if (!el) return;
          if (el.tagName === "SELECT") {
            el.value = String(v === "" ? "Unknown" : v);
          } else {
            el.value = v === "" ? "" : String(v);
          }
        });
        const status = document.getElementById("sample-status");
        if (status) {
          status.textContent = `Loaded: ${data.label} (est. Donor Selection prob ~${(data.approx_prob * 100).toFixed(1)}%). Click "Predict & Explain" to run all 4 models + SHAP.`;
          status.classList.remove("hidden");
        }
      } catch (err) {
        console.error(err);
      }
    });
  });

  // Live BMI auto-hint
  const hEl = document.querySelector('[name="HeightIn"]');
  const wEl = document.querySelector('[name="WeightKg"]');
  const bmiEl = document.querySelector('[name="BMI"]');
  function updateBmiPlaceholder() {
    if (!hEl || !wEl || !bmiEl) return;
    const h = parseFloat(hEl.value);
    const w = parseFloat(wEl.value);
    if (h > 12 && w > 0.5) {
      const m = h * 0.0254;
      const bmi = w / (m * m);
      bmiEl.placeholder = `Auto: ${bmi.toFixed(1)}`;
    }
  }
  if (hEl && wEl) {
    hEl.addEventListener("input", updateBmiPlaceholder);
    wEl.addEventListener("input", updateBmiPlaceholder);
    updateBmiPlaceholder();
  }

  // Global SHAP model tabs on /models page
  document.querySelectorAll("[data-shap-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.shapTab;
      document.querySelectorAll("[data-shap-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.querySelectorAll("[data-shap-panel]").forEach((panel) => {
        panel.classList.toggle("hidden", panel.dataset.shapPanel !== target);
      });
    });
  });
});
