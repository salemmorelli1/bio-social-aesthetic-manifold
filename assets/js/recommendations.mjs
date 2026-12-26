/** Render the Python plan. Comparisons exist only in this tab's memory. */
const byId = (id) => document.getElementById(id);

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function signed(value) {
  return value > 0 ? "+" + value : String(value);
}

export function comparisonText(saved, current) {
  if (!saved) return "";
  const messages = [];
  if (saved.score !== null) {
    const change = current.score === null ? "current score unavailable" :
      signed(current.score - saved.score) + " points";
    messages.push(`Pinned portrait ${saved.score}/100 · ${change}`);
  }
  if (saved.rating !== null) {
    const change = current.goal !== saved.goal ? "return to the same goal to compare" :
      current.rating === null ? "rate this look to compare" :
      signed(current.rating - saved.rating) + " on your scale";
    messages.push(`${saved.goal} · pinned rating ${saved.rating}/10 · ${change}`);
  }
  return messages.join(". ") + ".";
}

function scoreText(score) {
  return score === null ? "Incomplete" : score + " / 100";
}

export function createPlanUI(choosePhoto, inspectMetric) {
  const panel = byId("recommendations"), goal = byId("style-goal"), tips = byId("style-tips");
  const parts = byId("portrait-parts"), score = byId("portrait-score"), basis = byId("plan-basis");
  const retake = byId("retake-plan"), rating = byId("style-rating"), pin = byId("pin-score");
  const forget = byId("forget-score"), change = byId("score-change");
  const heading = byId("portrait-heading");
  let active = null, selected = null, saved = null;

  for (let i = 1; i <= 10; i++) rating.add(new Option(i + " / 10", String(i)));

  function current() {
    return {
      score: active.portrait.score,
      goal: active.goals[goal.value].label,
      rating: rating.value ? Number(rating.value) : null,
    };
  }

  function compare() {
    const now = current();
    pin.disabled = now.rating === null && now.score === null;
    pin.textContent = saved ? "Replace pinned scores" : "Pin scores";
    forget.hidden = !saved;
    change.textContent = comparisonText(saved, now);
  }

  function showGoal() {
    selected = active.selected_goal = goal.value;
    rating.value = "";
    tips.replaceChildren();
    const general = active.style_basis === "general";
    basis.textContent = general
      ? "General ideas only. Retake under the capture guidelines to tailor these tips to your proportions."
      : "Try one change at a time. The measurements suggest where to experiment. You decide which look works.";
    active.goals[selected].tips.forEach((tip, index) => {
      const card = document.createElement("article");
      const caption = "0" + (index + 1) + " · " + tip.area;
      card.append(element("p", caption, "section-label"), element("h3", tip.title),
        element("p", tip.action), element("p", tip.why, "guide-note"));
      if (tip.metric) {
        const inspect = element("button", "See measurement ↓", "text-button");
        inspect.type = "button";
        inspect.setAttribute("aria-label", "See measurement for " + tip.area);
        inspect.addEventListener("click", () => inspectMetric(tip.metric));
        card.append(inspect);
      }
      tips.append(card);
    });
    compare();
  }

  function showPortrait(portrait) {
    score.textContent = scoreText(portrait.score);
    heading.textContent = portrait.score === 100 ? "All four targets met" :
      portrait.score === null ? "Complete the missing checks" : "How to raise your score";
    for (const item of portrait.parts) {
      const row = document.createElement("div");
      const head = document.createElement("div");
      const value = item.earned === null ? "Unavailable" : item.earned + "/" + portrait.max_per_part;
      head.append(element("strong", item.label), element("span", value));
      row.append(head, element("p", [item.reading, item.target].filter(Boolean).join(" · "), "guide-note"));
      if (item.action) {
        const action = element("p", item.action);
        if (item.available) action.prepend(element("strong", "Up to +" + item.available + " pts "));
        row.append(action);
      }
      parts.append(row);
    }
  }

  function clearRetake() {
    retake.hidden = true;
    retake.replaceChildren();
  }

  function showRetake(report) {
    const portrait = report.recommendations.portrait;
    clearRetake();
    retake.append(element("strong", "Portrait setup · " + scoreText(portrait.score)));
    for (const part of portrait.parts.filter((p) => p.action).slice(0, 2)) {
      retake.append(element("p", part.action));
    }
    retake.append(element("p", "This checks photo setup only. Retake for tailored styling, or select exploratory measurements for general tips."));
    retake.hidden = false;
  }

  function reset() {
    active = null;
    panel.hidden = true;
    score.textContent = change.textContent = basis.textContent = heading.textContent = "";
    rating.value = "";
    goal.replaceChildren();
    tips.replaceChildren();
    parts.replaceChildren();
    clearRetake();
  }

  goal.addEventListener("change", showGoal);
  rating.addEventListener("change", compare);
  pin.addEventListener("click", () => {
    saved = current();
    compare();
  });
  forget.addEventListener("click", () => {
    saved = null;
    compare();
    pin.focus();
  });
  byId("next-photo").addEventListener("click", choosePhoto);

  return {
    reset, clearRetake, showRetake,
    forget() {
      saved = selected = null;
      reset();
    },
    render(plan) {
      reset();
      active = plan;
      for (const [key, { label }] of Object.entries(plan.goals)) goal.add(new Option(label, key));
      goal.value = selected ?? plan.selected_goal;
      showGoal();
      showPortrait(plan.portrait);
      panel.hidden = false;
    },
  };
}
