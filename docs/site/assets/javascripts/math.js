function renderLaminaMath() {
  document.querySelectorAll(".arithmatex").forEach(function (element) {
    if (element.querySelector(".katex")) return;
    let text = element.textContent.trim();
    const display = element.tagName === "DIV";
    // Generic arithmatex delimiters are two-character \[...\] or \(...\).
    if ((text.startsWith("\\[") && text.endsWith("\\]")) ||
        (text.startsWith("\\(") && text.endsWith("\\)"))) text = text.slice(2, -2);
    try { katex.render(text, element, {displayMode: display, throwOnError: true, strict: "error", trust: false}); }
    catch (error) { element.dataset.mathError = error.message; console.error(error); }
  });
}
if (typeof document$ !== "undefined") document$.subscribe(renderLaminaMath);
else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", renderLaminaMath);
else renderLaminaMath();
