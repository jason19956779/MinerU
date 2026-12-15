({ element, props }) => {
    const menu = element.querySelector("details");
    const list = menu.querySelector(".mineru-recent-items");

    // Only completed receipts from this tab. Never persist paths, tokens or documents in browser storage.
    let entries = [];
    let pending = null;
    let sequence = 0;
    const skip = () => ({ __type__: "update" });
    const showSettings = (value) => {
        const label = document.querySelector(".mineru-result-settings");
        if (label) label.textContent = value;
    };
    const display = (item, formats) => {
        pending = null;
        showSettings(item.settings);
        const preview = window.__mineruPdfPreview;
        preview.conversion = "";
        if (item.pdf) preview.invoke("restore", item.pdf, item.file, null, item.key);
        return [item.html, item.json, item.key, ...formats.map(([, value]) => ({ ...skip(), value, interactive: true }))];
    };
    const render = () => {
        list.replaceChildren(...entries.map(item => {
            const button = document.createElement("button");
            button.type = "button";
            const label = document.createElement("span");
            label.textContent = item.file.orig_name || item.file.path.split(/[\\/]/).pop();
            button.title = label.textContent;
            const time = document.createElement("time");
            time.textContent = item.settings + " / " + item.time;
            button.append(label, time);
            button.onclick = () => {
                menu.open = false;
                props.value = JSON.stringify({ key: item.key, sequence: ++sequence });
            };
            return button;
        }));
    };
    menu.querySelector("button").onclick = () => {
        entries = [];
        pending = null;
        render();
    };
    window.__mineruHistory = {
        save(file, key, html, json, pdf, receipt) {
            if (!file?.path || file.path !== window.__mineruPdfPreview.source) return;
            pending = null;
            const tier = receipt.scan_level || "";
            const settings = tier.charAt(0).toUpperCase() + tier.slice(1) +
                (receipt.parse_mode ? " / OCR " + (receipt.parse_mode === "ocr" ? "on" : "off") : "");
            showSettings(settings);
            const item = { file, key, html, json, pdf, settings,
                time: new Date().toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", second: "2-digit" }) };
            entries = [item, ...entries.filter(e => e.key !== key)].slice(0, 10);
            // Bound retained snapshots as well as count. Always keep the most recent result.
            let remaining = 32 * 1024 * 1024;
            entries = entries.filter((entry, index) => {
                remaining -= entry.html.length + entry.json.length;
                return !index || remaining >= 0;
            });
            render();
        },
        reset() { showSettings(""); },
        open(value, formats) {
            const selection = JSON.parse(value || "{}");
            const item = entries.find(e => e.key === selection.key && sequence === selection.sequence);
            const unchanged = Array.from({ length: formats.length + 3 }, skip);
            if (!item || (window.__mineruConversion?.runId && !window.__mineruConversion.terminal)) return [skip(), ...unchanged];
            if (window.__mineruPdfPreview.source === item.file.path) return [skip(), ...display(item, formats)];
            window.__mineruPdfPreview.clear();
            pending = item;
            return [item.file, ...unchanged];
        },
        cancel() { pending = null; },
        restore(file, ticket, formats) {
            const preview = window.__mineruPdfPreview;
            if (!pending || pending.file.path !== file?.path || preview.source !== file.path ||
                JSON.parse(ticket || "{}").id !== preview.sourceId || preview.conversion) {
                return Array.from({ length: formats.length + 3 }, skip);
            }
            return display(pending, formats);
        },
    };
}
