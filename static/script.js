const form = document.getElementById("form");
const panel = document.querySelector("aside");
const button = form.querySelector("button");
const $ = (id) => document.getElementById(id);
const TEXT = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"];

function percentIncome() {
  const income = Number(form.person_income.value);
  return income > 0 ? Number((form.loan_amnt.value / income).toFixed(2)) : 0;
}

function updateRatio() {
  $("ratio").textContent = Math.round(percentIncome() * 100) + "%";
}

form.addEventListener("input", () => {
  updateRatio();
  panel.classList.add("stale"); // the shown result no longer matches the form
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  for (const key in data) if (!TEXT.includes(key)) data[key] = Number(data[key]);
  data.loan_percent_income = percentIncome();

  button.disabled = true;
  button.textContent = "Checking…";
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    if (!res.ok) throw new Error(`The server returned error ${res.status}.`);
    show(await res.json());
  } catch (error) {
    panel.className = "";
    $("verdict").textContent = "Check failed";
    $("prob").textContent = "–";
    $("fill").style.width = "0";
    $("mark").hidden = true;
    $("note").textContent = error.message + " Check your inputs and try again.";
  } finally {
    button.disabled = false;
    button.textContent = "Check risk";
  }
});

function show(r) {
  const pct = (x) => (x * 100).toFixed(1) + "%";
  panel.className = r.default_prediction ? "high" : "";
  $("verdict").textContent = r.Result;
  $("prob").textContent = pct(r.default_probability);
  $("fill").style.width = pct(r.default_probability);
  $("mark").style.left = pct(r.threshold);
  $("mark").hidden = false;
  $("note").textContent = `Chance of default. Applications at ${pct(r.threshold)} or above are high risk.`;
}

updateRatio();
