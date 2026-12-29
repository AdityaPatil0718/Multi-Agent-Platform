// Small Markdown renderer for assistant replies. It builds DOM nodes and never
// uses innerHTML, so model output cannot inject markup.
const FENCE = /^\s*```\s*([\w+#.-]*)\s*$/;
const HEADING = /^(#{1,4})\s+(.*)$/;
const UL = /^\s*[-*+]\s+(.*)$/;
const OL = /^\s*\d+[.)]\s+(.*)$/;
const HR = /^\s*(-{3,}|\*{3,}|_{3,})\s*$/;
const INLINE = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[[^\]\n]+\]\(https?:\/\/[^)\s]+\))/g;
const LINK = /^\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)$/;

export function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function inline(text) {
  return text.split(INLINE).filter(Boolean).map((part) => {
    const link = LINK.exec(part);
    if (link) {
      return el("a", { href: link[2], target: "_blank", rel: "noopener noreferrer" }, link[1]);
    }
    if (part.length > 2 && part.startsWith("`") && part.endsWith("`")) {
      return el("code", {}, part.slice(1, -1));
    }
    if (part.length > 4 && part.startsWith("**") && part.endsWith("**")) {
      return el("strong", {}, part.slice(2, -2));
    }
    return part;
  });
}

function codeBlock(lang, text) {
  const copy = el("button", { type: "button", textContent: "Copy" });
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(text);
      copy.textContent = "Copied";
      setTimeout(() => { copy.textContent = "Copy"; }, 1500);
    } catch { /* clipboard unavailable */ }
  });
  return el("div", { className: "code" },
    el("div", { className: "code-head" }, el("span", {}, lang || "code"), copy),
    el("pre", {}, el("code", {}, text)));
}

export function renderMarkdown(source) {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  const out = document.createDocumentFragment();
  let paragraph = [];
  const flush = () => {
    if (paragraph.length) out.append(el("p", {}, ...inline(paragraph.join("\n"))));
    paragraph = [];
  };

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    let match;
    if ((match = FENCE.exec(line))) {
      flush();
      const code = [];
      // An unclosed fence (still streaming) runs to the end of the text.
      for (i += 1; i < lines.length && !FENCE.test(lines[i]); i += 1) code.push(lines[i]);
      out.append(codeBlock(match[1], code.join("\n")));
    } else if (!line.trim()) {
      flush();
    } else if (HR.test(line)) {
      flush();
      out.append(el("hr"));
    } else if ((match = HEADING.exec(line))) {
      flush();
      out.append(el(`h${match[1].length + 1}`, {}, ...inline(match[2])));
    } else if (UL.test(line) || OL.test(line)) {
      flush();
      const pattern = UL.test(line) ? UL : OL;
      const list = el(pattern === UL ? "ul" : "ol");
      if (pattern === OL) list.start = parseInt(line, 10);
      for (; i < lines.length && (match = pattern.exec(lines[i])); i += 1) {
        list.append(el("li", {}, ...inline(match[1])));
      }
      i -= 1;
      out.append(list);
    } else {
      paragraph.push(line);
    }
  }
  flush();
  return out;
}
