/*
 * Markdown renderer for chat messages. No dependencies and no DOM access.
 *
 * All text is HTML-escaped before any tag is added, so model output, web content and user
 * messages can't inject markup. Runs on every streamed token, so unfinished markdown
 * (an unclosed code block, half a table) must still render sensibly.
 */

const MD_FENCE = /^(\s*)(`{3,}|~{3,})\s*([^`]*)$/;
const MD_HEADING = /^ {0,3}(#{1,6})(?:\s+(.*?))?(?:\s+#+)?\s*$/;
const MD_RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const MD_QUOTE = /^ {0,3}>\s?/;
const MD_LIST_ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(?:\s+(.*))?$/;
const MD_TABLE_DIVIDER = /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/;

function escapeMarkdownHtml(text) {
    return text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

/** Render a chat message to safe HTML. */
function formatText(text) {
    // \x00 marks stashed fragments in renderInline, so it must not occur in the input
    const clean = String(text ?? '').replace(/\x00/g, '').replace(/\r\n?/g, '\n');
    return renderBlocks(clean.split('\n').map(line => line.replace(/\t/g, '    ')));
}

function indentOf(line) {
    return line.length - line.trimStart().length;
}

function isTableStart(lines, i) {
    return lines[i].includes('|') && i + 1 < lines.length
        && lines[i + 1].includes('|') && MD_TABLE_DIVIDER.test(lines[i + 1]);
}

/** True if this line ends the paragraph before it. */
function startsBlock(lines, i) {
    const line = lines[i];
    if (MD_FENCE.test(line) || MD_HEADING.test(line) || MD_RULE.test(line)
        || MD_QUOTE.test(line) || isTableStart(lines, i)) return true;
    // Only "1." can interrupt text, so a wrapped line starting "1986. " stays text
    const item = line.match(MD_LIST_ITEM);
    return Boolean(item && item[3] && (/^[-*+]$/.test(item[2]) || parseInt(item[2], 10) === 1));
}

function renderBlocks(lines) {
    let html = '';
    let i = 0;

    while (i < lines.length) {
        const line = lines[i];
        if (!line.trim()) {
            i++;
            continue;
        }

        const fence = line.match(MD_FENCE);
        if (fence) {
            const closing = new RegExp(`^\\s*\\${fence[2][0]}{${fence[2].length},}\\s*$`);
            const code = [];
            i++;
            while (i < lines.length && !closing.test(lines[i])) {
                code.push(lines[i].slice(Math.min(indentOf(lines[i]), fence[1].length)));
                i++;
            }
            i++;  // closing fence, or past the end if it hasn't arrived yet
            html += `<pre><code>${escapeMarkdownHtml(code.join('\n'))}</code></pre>`;
            continue;
        }

        const heading = line.match(MD_HEADING);
        if (heading) {
            const level = heading[1].length;
            html += `<h${level}>${renderInline(heading[2] || '')}</h${level}>`;
            i++;
            continue;
        }

        if (MD_RULE.test(line)) {
            html += '<hr>';
            i++;
            continue;
        }

        if (isTableStart(lines, i)) {
            const table = renderTable(lines, i);
            html += table.html;
            i = table.next;
            continue;
        }

        if (MD_QUOTE.test(line)) {
            const quoted = [];
            while (i < lines.length && MD_QUOTE.test(lines[i])) {
                quoted.push(lines[i].replace(MD_QUOTE, ''));
                i++;
            }
            html += `<blockquote>${renderBlocks(quoted)}</blockquote>`;
            continue;
        }

        if (MD_LIST_ITEM.test(line)) {
            const list = renderList(lines, i);
            html += list.html;
            i = list.next;
            continue;
        }

        const paragraph = [line];
        i++;
        while (i < lines.length && lines[i].trim() && !startsBlock(lines, i)) {
            paragraph.push(lines[i]);
            i++;
        }
        html += `<p>${renderInline(paragraph.map(l => l.trim()).join('\n'))}</p>`;
    }
    return html;
}

function renderList(lines, start) {
    const first = lines[start].match(MD_LIST_ITEM);
    const baseIndent = first[1].length;
    const isOrdered = marker => /\d/.test(marker);
    const ordered = isOrdered(first[2]);
    const items = [];
    let contentIndent = 0;
    let i = start;

    while (i < lines.length) {
        const line = lines[i];

        if (!line.trim()) {
            // A blank line ends the list unless the next text belongs to it
            let next = i + 1;
            while (next < lines.length && !lines[next].trim()) next++;
            if (next >= lines.length) break;
            const nextItem = lines[next].match(MD_LIST_ITEM);
            const sameList = nextItem && !MD_RULE.test(lines[next])
                && isOrdered(nextItem[2]) === ordered;
            if (indentOf(lines[next]) <= baseIndent && !sameList) break;
            items[items.length - 1].push('');
            i = next;
            continue;
        }

        const item = line.match(MD_LIST_ITEM);
        if (item && item[1].length <= baseIndent + 1 && !MD_RULE.test(line)) {
            if (isOrdered(item[2]) !== ordered || item[1].length < baseIndent) break;
            items.push([item[3] || '']);
            contentIndent = item[1].length + item[2].length + 1;
        } else if (indentOf(line) > baseIndent) {
            items[items.length - 1].push(line.slice(Math.min(indentOf(line), contentIndent)));
        } else if (startsBlock(lines, i) || !lines[i - 1].trim()) {
            break;
        } else {
            items[items.length - 1].push(line);  // wrapped text without an indent
        }
        i++;
    }

    const body = items.map(item => {
        // Drop the <p> around an item's own text so lists stay compact
        const html = renderBlocks(item).replace(/^<p>([\s\S]*?)<\/p>/, '$1');
        return `<li>${html}</li>`;
    }).join('');
    const number = parseInt(first[2], 10);
    const open = ordered ? (number === 1 ? '<ol>' : `<ol start="${number}">`) : '<ul>';
    return { html: `${open}${body}${ordered ? '</ol>' : '</ul>'}`, next: i };
}

function splitTableRow(line) {
    return line.trim().replace(/^\|/, '').replace(/(^|[^\\])\|$/, '$1')
        .split(/(?<!\\)\|/).map(cell => cell.trim().replace(/\\\|/g, '|'));
}

function renderTable(lines, start) {
    const header = splitTableRow(lines[start]);
    const aligns = splitTableRow(lines[start + 1]).map(cell => {
        if (/^:-*:$/.test(cell)) return ' style="text-align:center"';
        return cell.endsWith(':') ? ' style="text-align:right"' : '';
    });
    const row = (cells, tag) => '<tr>' + header.map((_, c) =>
        `<${tag}${aligns[c] || ''}>${renderInline(cells[c] || '')}</${tag}>`).join('') + '</tr>';

    let i = start + 2;
    let body = '';
    while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        body += row(splitTableRow(lines[i]), 'td');
        i++;
    }
    return {
        html: `<div class="table-wrap"><table><thead>${row(header, 'th')}</thead><tbody>${body}</tbody></table></div>`,
        next: i,
    };
}

function renderInline(text) {
    // Finished fragments are swapped for \x00<n>\x00 so later rules can't change them
    const stash = [];
    const keep = html => `\x00${stash.push(html) - 1}\x00`;

    return escapeMarkdownHtml(text)
        .replace(/(?<!`)(`+)(?!`)([\s\S]*?[^`])\1(?!`)/g,
            (_, ticks, code) => keep(`<code>${code.trim()}</code>`))
        .replace(/\[([^\]\n]+)\]\((https?:\/\/(?:[^\s()\x00]|\([^\s()\x00]*\))+)\)/g,
            (_, label, url) => keep(`<a href="${url}" target="_blank" rel="noopener noreferrer" class="source-link">`)
                + label + keep('</a>'))
        .replace(/\\([\\`*_{}[\]()#+\-.!|~])/g, (_, char) => keep(char))
        .replace(/\*\*\*(?=\S)([\s\S]*?\S)\*\*\*/g, '<strong><em>$1</em></strong>')
        .replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g, '<strong>$1</strong>')
        .replace(/(?<!\w)__(?=\S)([\s\S]*?\S)__(?!\w)/g, '<strong>$1</strong>')
        .replace(/(?<![*\w])\*(?=[^\s*])([^*\n]*[^\s*])\*(?![*\w])/g, '<em>$1</em>')
        .replace(/(?<![_\w])_(?=[^\s_])([^_\n]*[^\s_])_(?![_\w])/g, '<em>$1</em>')
        .replace(/~~(?=\S)([\s\S]*?\S)~~/g, '<del>$1</del>')
        .replace(/&lt;br\s*\/?&gt;/gi, '<br>')
        .replace(/\n/g, '<br>')
        .replace(/\x00(\d+)\x00/g, (_, n) => stash[Number(n)]);
}

// Lets the tests load this file in Node; browsers use the globals above
if (typeof module !== 'undefined') module.exports = { formatText };
