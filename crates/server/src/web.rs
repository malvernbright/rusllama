//! Web search + page reading + date helpers, used to ground answers in current information.

use anyhow::{anyhow, bail, Result};
use serde::Serialize;
use std::io::Read;
use std::net::IpAddr;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Source {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

const UA: &str = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0";

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .redirects(4)
        .timeout_connect(Duration::from_secs(6))
        .timeout_read(Duration::from_secs(8))
        .user_agent(UA)
        .build()
}

// ------------------------------------------------------------------ dates

/// Days since 1970-01-01 -> (year, month, day). Howard Hinnant's algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// e.g. "Tuesday, 1 December 2026 (UTC)"
pub fn date_line(epoch_secs: u64) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let days = (epoch_secs / 86_400) as i64;
    let (y, m, d) = civil_from_days(days);
    let wd = (days + 4).rem_euclid(7) as usize; // 1970-01-01 was a Thursday
    format!(
        "{}, {} {} {} (UTC)",
        DAYS[wd],
        d,
        MONTHS[(m - 1) as usize],
        y
    )
}

pub fn today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    date_line(secs)
}

// ----------------------------------------------------------------- search

pub fn provider_name() -> &'static str {
    if std::env::var("RUSLLAMA_SEARXNG_URL").is_ok() {
        "SearXNG"
    } else if std::env::var("BRAVE_API_KEY").is_ok() {
        "Brave Search"
    } else {
        "DuckDuckGo"
    }
}

pub fn search(query: &str, n: usize) -> Result<Vec<Source>> {
    let q = query.trim();
    if q.is_empty() {
        bail!("empty search query");
    }
    let a = agent();
    let mut out = if let Ok(base) = std::env::var("RUSLLAMA_SEARXNG_URL") {
        let url = format!("{}/search", base.trim_end_matches('/'));
        let body = a
            .get(&url)
            .query("q", q)
            .query("format", "json")
            .call()
            .map_err(|e| anyhow!("SearXNG request failed: {e}"))?
            .into_string()?;
        parse_searxng(&body)?
    } else if let Ok(key) = std::env::var("BRAVE_API_KEY") {
        let body = a
            .get("https://api.search.brave.com/res/v1/web/search")
            .query("q", q)
            .query("count", &n.to_string())
            .set("X-Subscription-Token", &key)
            .set("Accept", "application/json")
            .call()
            .map_err(|e| anyhow!("Brave Search request failed: {e}"))?
            .into_string()?;
        parse_brave(&body)?
    } else {
        let body = a
            .get("https://html.duckduckgo.com/html/")
            .query("q", q)
            .call()
            .map_err(|e| anyhow!("DuckDuckGo request failed: {e}"))?
            .into_string()?;
        parse_ddg(&body)
    };
    out.truncate(n);
    if out.is_empty() {
        bail!("the search provider returned no results (it may be rate-limiting or blocking this request)");
    }
    Ok(out)
}

pub fn parse_searxng(body: &str) -> Result<Vec<Source>> {
    let v: serde_json::Value = serde_json::from_str(body)?;
    Ok(v["results"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|r| {
                    Some(Source {
                        title: clean(r["title"].as_str()?),
                        url: r["url"].as_str()?.to_string(),
                        snippet: clean(r["content"].as_str().unwrap_or("")),
                    })
                })
                .collect()
        })
        .unwrap_or_default())
}

pub fn parse_brave(body: &str) -> Result<Vec<Source>> {
    let v: serde_json::Value = serde_json::from_str(body)?;
    Ok(v["web"]["results"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|r| {
                    Some(Source {
                        title: clean(r["title"].as_str()?),
                        url: r["url"].as_str()?.to_string(),
                        snippet: clean(&strip_tags(r["description"].as_str().unwrap_or(""))),
                    })
                })
                .collect()
        })
        .unwrap_or_default())
}

/// Parse DuckDuckGo's HTML results page.
pub fn parse_ddg(html: &str) -> Vec<Source> {
    let mut out = Vec::new();
    let marks: Vec<usize> = html.match_indices("result__a").map(|(i, _)| i).collect();
    for (k, &pos) in marks.iter().enumerate() {
        let next = marks.get(k + 1).copied().unwrap_or(html.len());
        // the opening <a ...> tag containing this class
        let tag_start = match html[..pos].rfind("<a") {
            Some(i) => i,
            None => continue,
        };
        let tag_end = match html[pos..].find('>') {
            Some(i) => pos + i,
            None => continue,
        };
        let tag = &html[tag_start..tag_end];
        let href = match attr(tag, "href") {
            Some(h) => decode_entities(&h),
            None => continue,
        };
        let url = match resolve_ddg_url(&href) {
            Some(u) => u,
            None => continue, // ads and tracking links
        };
        let title_end = html[tag_end..].find("</a>").map_or(next, |i| tag_end + i);
        let title = clean(&strip_tags(&html[tag_end + 1..title_end]));

        let region = &html[title_end..next.max(title_end)];
        let snippet = region
            .find("result__snippet")
            .and_then(|i| {
                let from = region[i..].find('>')? + i + 1;
                let to = region[from..].find("</").map_or(region.len(), |j| from + j);
                // snippets may contain <b> tags: take until the closing </a> or </td>
                let end = ["</a>", "</td>"]
                    .iter()
                    .filter_map(|t| region[from..].find(t).map(|j| from + j))
                    .min()
                    .unwrap_or(to);
                Some(clean(&strip_tags(&region[from..end])))
            })
            .unwrap_or_default();
        if !title.is_empty() {
            out.push(Source {
                title,
                url,
                snippet,
            });
        }
    }
    out
}

fn resolve_ddg_url(href: &str) -> Option<String> {
    if href.contains("duckduckgo.com/y.js") || href.contains("ad_provider") {
        return None;
    }
    if let Some(i) = href.find("uddg=") {
        let rest = &href[i + 5..];
        let enc = rest.split('&').next().unwrap_or(rest);
        let url = percent_decode(enc);
        return url.starts_with("http").then_some(url);
    }
    if href.starts_with("http://") || href.starts_with("https://") {
        return Some(href.to_string());
    }
    if let Some(rest) = href.strip_prefix("//") {
        return Some(format!("https://{rest}"));
    }
    None
}

fn attr(tag: &str, name: &str) -> Option<String> {
    let pat = format!("{name}=\"");
    let i = tag.find(&pat)? + pat.len();
    let j = tag[i..].find('"')? + i;
    Some(tag[i..j].to_string())
}

pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hi = (b[i + 1] as char).to_digit(16);
            let lo = (b[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ------------------------------------------------------------ page reading

fn host_is_private(url: &str) -> bool {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let hostport = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = hostport.rsplit_once('@').map_or(hostport, |(_, h)| h);
    let host = if let Some(h) = host.strip_prefix('[') {
        h.split(']').next().unwrap_or(h)
    } else {
        host.rsplit_once(':').map_or(host, |(h, _)| h)
    };
    if host.eq_ignore_ascii_case("localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
    {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => {
            ip.is_private() || ip.is_loopback() || ip.is_link_local() || ip.is_unspecified()
        }
        Ok(IpAddr::V6(ip)) => ip.is_loopback() || ip.is_unspecified(),
        Err(_) => false,
    }
}

/// Fetch a page and return readable text (best effort), at most `max_chars`.
pub fn fetch_text(url: &str, max_chars: usize) -> Result<String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        bail!("unsupported URL scheme");
    }
    if host_is_private(url) && std::env::var("RUSLLAMA_ALLOW_PRIVATE_FETCH").is_err() {
        bail!("refusing to fetch a local/private address");
    }
    let resp = agent()
        .get(url)
        .call()
        .map_err(|e| anyhow!("fetch failed: {e}"))?;
    let ct = resp.content_type().to_lowercase();
    if !(ct.contains("text/html") || ct.contains("text/plain") || ct.contains("xml")) {
        bail!("not a text page ({ct})");
    }
    let mut buf = Vec::new();
    resp.into_reader().take(1_500_000).read_to_end(&mut buf)?;
    let html = String::from_utf8_lossy(&buf);
    Ok(truncate_words(&html_to_text(&html), max_chars))
}

pub fn html_to_text(html: &str) -> String {
    let mut s = html.to_string();
    for tag in [
        "script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside",
    ] {
        s = remove_blocks(&s, tag);
    }
    // prefer the main article body when there is one
    let lower = s.to_lowercase();
    for tag in ["article", "main"] {
        if let (Some(a), Some(b)) = (
            lower.find(&format!("<{tag}")),
            lower.rfind(&format!("</{tag}>")),
        ) {
            if b > a && b - a > 600 {
                s = s[a..b].to_string();
                break;
            }
        }
    }
    for t in [
        "</p>", "</div>", "</li>", "</h1>", "</h2>", "</h3>", "<br>", "<br/>", "<br />", "</tr>",
    ] {
        s = s.replace(t, &format!("{t}\n"));
    }
    clean_lines(&decode_entities(&strip_tags(&s)))
}

fn remove_blocks(s: &str, tag: &str) -> String {
    let lower = s.to_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while let Some(a) = lower[i..].find(&open) {
        let a = i + a;
        // make sure it is really this tag (e.g. <nav, not <navigation)
        let after = lower[a + open.len()..].chars().next().unwrap_or(' ');
        if !(after == '>' || after == ' ' || after == '\n' || after == '\t' || after == '/') {
            out.push_str(&s[i..a + open.len()]);
            i = a + open.len();
            continue;
        }
        out.push_str(&s[i..a]);
        match lower[a..].find(&close) {
            Some(b) => i = a + b + close.len(),
            None => {
                i = s.len();
                break;
            }
        }
    }
    out.push_str(&s[i.min(s.len())..]);
    out
}

pub fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out
}

pub fn decode_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn clean(s: &str) -> String {
    decode_entities(s)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn clean_lines(s: &str) -> String {
    let mut out = Vec::new();
    for line in s.lines() {
        let l = line.split_whitespace().collect::<Vec<_>>().join(" ");
        // drop tiny fragments (menu items, buttons) but keep real sentences
        if l.chars().count() >= 40 {
            out.push(l);
        }
    }
    out.join("\n")
}

pub fn truncate_words(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max).collect();
    match cut.rfind(char::is_whitespace) {
        Some(i) if i > max / 2 => format!("{}…", &cut[..i]),
        _ => format!("{cut}…"),
    }
}

// ------------------------------------------------------- prompt assembly

/// Build the grounded question that replaces the user's last message. The injected web text is
/// kept within `budget_chars` (scaled to the model's context window by the caller).
pub fn grounded_prompt(
    question: &str,
    sources: &[Source],
    pages: &[(usize, String)],
    today: &str,
    budget_chars: usize,
) -> String {
    let header = format!(
        "Web search results retrieved just now (today is {today}). Use them to answer the question. \
Cite sources as [1], [2]. If the results do not contain the answer, say so instead of guessing.\n\n"
    );
    let q_line = format!("Question: {question}");
    let mut remaining = budget_chars.saturating_sub(header.len() + q_line.len());

    // Pass 1: titles, URLs and snippets, as many sources as fit.
    let mut entries: Vec<String> = Vec::new();
    for (i, src) in sources.iter().enumerate() {
        let mut e = format!("[{}] {} ({})\n", i + 1, src.title, src.url);
        if !src.snippet.is_empty() {
            e.push_str(&truncate_words(&src.snippet, 320));
            e.push('\n');
        }
        if e.len() + 1 > remaining {
            break;
        }
        remaining -= e.len() + 1;
        entries.push(e);
    }

    // Pass 2: spend what is left on page excerpts, split evenly.
    let n_pages = pages
        .iter()
        .filter(|(i, _)| *i < entries.len())
        .count()
        .max(1);
    let per_page = (remaining / n_pages).min(1200);

    let mut s = header;
    for (i, e) in entries.iter().enumerate() {
        s.push_str(e);
        if per_page >= 200 {
            if let Some((_, text)) = pages.iter().find(|(idx, _)| *idx == i) {
                s.push_str("Excerpt: ");
                s.push_str(&truncate_words(text, per_page));
                s.push('\n');
            }
        }
        s.push('\n');
    }
    s.push_str(&q_line);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_line_known_values() {
        assert_eq!(date_line(1_796_083_200), "Tuesday, 1 December 2026 (UTC)");
        assert_eq!(date_line(1_709_209_800), "Thursday, 29 February 2024 (UTC)");
        assert_eq!(date_line(0), "Thursday, 1 January 1970 (UTC)");
    }

    #[test]
    fn percent_decoding() {
        assert_eq!(
            percent_decode("https%3A%2F%2Fexample.com%2Fa%3Fb%3D1"),
            "https://example.com/a?b=1"
        );
        assert_eq!(percent_decode("a+b%20c"), "a b c");
        assert_eq!(percent_decode("100%"), "100%"); // dangling % is kept
    }

    const DDG: &str = r#"
<div class="result results_links results_links_deep web-result">
 <h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fnews%3Fid%3D1&amp;rut=abc">Big &amp; <b>Tech</b> News</a></h2>
 <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fnews%3Fid%3D1&amp;rut=abc">Latest <b>updates</b> from the industry &amp; more.</a>
</div>
<div class="result result--ad">
 <h2 class="result__title"><a rel="nofollow" class="result__a" href="https://duckduckgo.com/y.js?ad_provider=bingv7aa&amp;u=x">Sponsored thing</a></h2>
 <a class="result__snippet" href="x">Buy now</a>
</div>
<div class="result">
 <h2 class="result__title"><a rel="nofollow" class="result__a" href="https://second.org/page">Second result</a></h2>
 <a class="result__snippet" href="https://second.org/page">Second snippet text</a>
</div>"#;

    #[test]
    fn parses_ddg_and_skips_ads() {
        let r = parse_ddg(DDG);
        assert_eq!(r.len(), 2, "{r:?}");
        assert_eq!(r[0].url, "https://example.com/news?id=1");
        assert_eq!(r[0].title, "Big & Tech News");
        assert_eq!(r[0].snippet, "Latest updates from the industry & more.");
        assert_eq!(r[1].url, "https://second.org/page");
        assert_eq!(r[1].snippet, "Second snippet text");
    }

    #[test]
    fn parses_searxng_and_brave() {
        let s = parse_searxng(
            r#"{"results":[{"title":"T","url":"https://a.b","content":"C &amp; D"},{"url":"x"}]}"#,
        )
        .unwrap();
        assert_eq!(
            s,
            vec![Source {
                title: "T".into(),
                url: "https://a.b".into(),
                snippet: "C & D".into()
            }]
        );
        let b = parse_brave(r#"{"web":{"results":[{"title":"B","url":"https://c.d","description":"hello <strong>world</strong>"}]}}"#).unwrap();
        assert_eq!(b[0].snippet, "hello world");
    }

    #[test]
    fn extracts_readable_text() {
        let html = "<html><head><style>p{}</style><script>var x=1;</script></head><body><nav>Home About Contact us today</nav>\
<article><p>This is the first paragraph of the article, long enough to be kept as real content.</p>\
<p>Second paragraph &amp; more text that is also long enough to survive the short-fragment filter.</p>\
<p>pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad</p>\
</article><footer>copyright</footer></body></html>";
        let t = html_to_text(html);
        assert!(t.contains("first paragraph"), "{t}");
        assert!(t.contains("Second paragraph & more"), "{t}");
        assert!(!t.contains("var x"), "{t}");
        assert!(!t.contains("Home About"), "{t}");
    }

    #[test]
    fn blocks_private_hosts() {
        for u in [
            "http://localhost:8080/x",
            "http://127.0.0.1/a",
            "http://192.168.1.5/",
            "http://[::1]/",
            "http://10.0.0.2:81/",
            "http://user@169.254.1.1/",
        ] {
            assert!(host_is_private(u), "{u}");
        }
        assert!(!host_is_private("https://example.com/"));
        assert!(!host_is_private("http://8.8.8.8/"));
    }

    #[test]
    fn grounded_prompt_has_sources_and_question() {
        let s = vec![Source {
            title: "T".into(),
            url: "https://a.b".into(),
            snippet: "snip".into(),
        }];
        let page = "word ".repeat(400);
        let p = grounded_prompt(
            "What happened?",
            &s,
            &[(0, page)],
            "Tuesday, 1 December 2026 (UTC)",
            5000,
        );
        assert!(p.contains("[1] T (https://a.b)"));
        assert!(p.contains("Excerpt: word"));
        assert!(p.ends_with("Question: What happened?"));
    }

    #[test]
    fn grounded_prompt_respects_budget() {
        let many: Vec<Source> = (0..8)
            .map(|i| Source {
                title: format!("Title {i}"),
                url: format!("https://example.com/{i}"),
                snippet: "snippet words ".repeat(40),
            })
            .collect();
        let pages: Vec<(usize, String)> = (0..2).map(|i| (i, "page words ".repeat(300))).collect();
        for budget in [1200usize, 2500, 5000] {
            let p = grounded_prompt("Q?", &many, &pages, "today", budget);
            // the question and header are always kept; everything else must fit the budget
            assert!(
                p.len() <= budget + 40,
                "budget {budget} but prompt is {}",
                p.len()
            );
            assert!(p.ends_with("Question: Q?"));
        }
        // a tiny budget keeps the question but drops sources rather than overflowing
        let tiny = grounded_prompt("Q?", &many, &pages, "today", 10);
        assert!(tiny.ends_with("Question: Q?") && !tiny.contains("https://example.com/0"));
    }
}
