import express from 'express';
import cors from 'cors';
import 'dotenv/config';
import OpenAI from 'openai';
import { getSubtitles } from 'youtube-caption-extractor';
import axios from 'axios';
import * as cheerio from 'cheerio';

const app = express();
const port = process.env.PORT || 5000;

app.use(cors());
app.use(express.json({ limit: '5mb' }));

const cerebras = new OpenAI({
  apiKey: process.env.CEREBRAS_API_KEY,
  baseURL: 'https://api.cerebras.ai/v1'
});

const MIN_TRANSCRIPT_WORDS = 80;
const MAX_TRANSCRIPT_CHARS = 45000;
const SUMMARY_MAX_TOKENS = 1800;
const CHAT_MAX_TOKENS = 500;
const TIMESTAMP_GROUP_SECONDS = 45;

const transcriptCache = new Map();
const TRANSCRIPT_CACHE_TTL_MS = 15 * 60 * 1000;

if (!process.env.CEREBRAS_API_KEY) {
  console.warn('[Cerebras Warning] CEREBRAS_API_KEY is missing in .env');
}

function getModelList() {
  return (
    process.env.CEREBRAS_MODELS || 'llama3.1-8b,llama-3.3-70b'
  )
    .split(',')
    .map((model) => model.trim())
    .filter(Boolean);
}

async function generateText({ messages, temperature = 0.15, maxTokens = SUMMARY_MAX_TOKENS }, maxRetries = 1) {
  const models = getModelList();
  const errors = [];

  for (const model of models) {
    try {
      console.log(`[Cerebras DEBUG] Trying model=${model}`);

      const completion = await cerebras.chat.completions.create({
        model,
        messages,
        temperature,
        max_tokens: maxTokens
      });

      return completion.choices?.[0]?.message?.content || '';
    } catch (error) {
      const status = error.status || error.response?.status || 'unknown';
      const message = error.message || 'No error.message';
      const raw = JSON.stringify(error, Object.getOwnPropertyNames(error), 2);

      const debugMessage = `[Cerebras DEBUG ERROR] model=${model} status=${status} message=${message}`;
      console.error(debugMessage);
      console.error(raw);

      errors.push({
        model,
        status,
        message
      });
    }
  }

  const friendly = new Error(
    `Cerebras request failed. Details: ${errors.map(e => `${e.model} -> status ${e.status}: ${e.message}`).join(' | ')}`
  );
  friendly.statusCode = errors.find(e => typeof e.status === 'number')?.status || 500;
  throw friendly;
}


function extractYouTubeId(url) {
  if (!url) return null;
  const match = url.match(/(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/|youtube\.com\/shorts\/)([a-zA-Z0-9_-]{11})/);
  return match ? match[1] : null;
}

function secondsToTimestamp(totalSeconds) {
  const sec = Math.max(0, Math.floor(Number(totalSeconds) || 0));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;

  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function cleanText(text) {
  return String(text || '')
    .replace(/\s+/g, ' ')
    .replace(/\[Music\]/gi, '')
    .replace(/\[Applause\]/gi, '')
    .trim();
}

function countWords(text) {
  return String(text || '').trim().split(/\s+/).filter(Boolean).length;
}

function cacheKey(videoId, language) {
  return `${videoId}::${language || 'English'}`;
}

function setCachedTranscript(videoId, language, transcript) {
  transcriptCache.set(cacheKey(videoId, language), {
    transcript,
    savedAt: Date.now()
  });
}

function getCachedTranscript(videoId, language) {
  const item = transcriptCache.get(cacheKey(videoId, language));
  if (!item) return null;

  if (Date.now() - item.savedAt > TRANSCRIPT_CACHE_TTL_MS) {
    transcriptCache.delete(cacheKey(videoId, language));
    return null;
  }

  return item.transcript;
}

function languageToCaptionCodes(language) {
  const map = {
    English: ['en'],
    Hindi: ['hi', 'en'],
    Telugu: ['te', 'en'],
    Tamil: ['ta', 'en'],
    Spanish: ['es', 'en'],
    French: ['fr', 'en'],
    German: ['de', 'en'],
    Mandarin: ['zh-Hans', 'zh-CN', 'zh', 'en'],
    Arabic: ['ar', 'en'],
    Japanese: ['ja', 'en'],
    Russian: ['ru', 'en'],
    Portuguese: ['pt', 'pt-BR', 'en']
  };

  return map[language] || ['en'];
}

function languageDisplayName(language) {
  const map = {
    English: 'English',
    Hindi: 'Hindi',
    Telugu: 'Telugu',
    Tamil: 'Tamil',
    Spanish: 'Spanish',
    French: 'French',
    German: 'German',
    Mandarin: 'Mandarin Chinese',
    Arabic: 'Arabic',
    Japanese: 'Japanese',
    Russian: 'Russian',
    Portuguese: 'Portuguese'
  };

  return map[language] || language || 'English';
}

function buildGroupedTranscript(lines) {
  const groups = [];

  for (const line of lines) {
    if (!line || !line.text) continue;

    const start = Number(line.start || 0);
    const groupStart = Math.floor(start / TIMESTAMP_GROUP_SECONDS) * TIMESTAMP_GROUP_SECONDS;
    const lastGroup = groups[groups.length - 1];

    if (!lastGroup || lastGroup.start !== groupStart) {
      groups.push({
        start: groupStart,
        texts: [cleanText(line.text)]
      });
    } else {
      lastGroup.texts.push(cleanText(line.text));
    }
  }

  return groups
    .map((group) => `⏱ ${secondsToTimestamp(group.start)} ${group.texts.join(' ')}`)
    .join('\n')
    .slice(0, MAX_TRANSCRIPT_CHARS);
}

async function fetchYouTubeTranscript(videoId, selectedLanguage) {
  const langs = Array.from(new Set([...languageToCaptionCodes(selectedLanguage), 'en']));

  for (const lang of langs) {
    try {
      const lines = await getSubtitles({ videoID: videoId, lang });

      if (Array.isArray(lines) && lines.length > 0) {
        const groupedTranscript = buildGroupedTranscript(lines);
        const words = countWords(groupedTranscript);

        console.log(`[Transcript] lang=${lang}, captionLines=${lines.length}, groupedWords=${words}`);

        if (words >= MIN_TRANSCRIPT_WORDS) {
          return {
            ok: true,
            text: groupedTranscript,
            captionCount: lines.length,
            langUsed: lang
          };
        }

        return {
          ok: false,
          tooShort: true,
          text: groupedTranscript,
          captionCount: lines.length,
          langUsed: lang
        };
      }
    } catch (err) {
      console.log(`[Transcript] Failed lang=${lang}: ${err.message}`);
    }
  }

  return { ok: false, tooShort: false, text: '', captionCount: 0, langUsed: null };
}

async function scrapeGeneralWebpage(url) {
  try {
    const { data } = await axios.get(url, {
      headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
      timeout: 10000
    });

    const $ = cheerio.load(data);
    $('script, style, nav, footer, header, iframe, noscript, head, svg').remove();

    const blocks = [];
    $('h1, h2, h3, p, li').each((i, el) => {
      const txt = cleanText($(el).text());
      if (txt.length > 40) blocks.push(txt);
    });

    return blocks.join(' ').slice(0, MAX_TRANSCRIPT_CHARS);
  } catch (err) {
    throw new Error('Scraper fail: ' + err.message);
  }
}

function cleanBriefInfoOutput(text) {
  return String(text || '')
    // Remove common bullet prefixes only at line start
    .replace(/^\s*[-*•]\s+/gm, '')
    .replace(/^\s*\d+\.\s+/gm, '')
    // Remove accidental headings
    .replace(/^#{1,6}\s*/gm, '')
    .replace(/^\s*(Brief Video Info|Brief Info|Summary|Overview)\s*:?\s*$/gim, '')
    // Preserve paragraph breaks but clean excessive blank lines
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function timestampToSeconds(timestamp) {
  const parts = String(timestamp).split(':').map(Number);
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return 0;
}

function estimateVideoDurationFromTranscript(transcript) {
  const matches = [...String(transcript || '').matchAll(/⏱\s*(\d{1,2}:\d{2}(?::\d{2})?)/g)];
  if (!matches.length) return 0;

  const lastTimestamp = matches[matches.length - 1][1];
  return timestampToSeconds(lastTimestamp);
}

function getBriefParagraphGuidance(durationSeconds) {
  if (!durationSeconds || durationSeconds < 180) {
    return 'Write 2 short timestamped paragraphs.';
  }

  if (durationSeconds < 480) {
    return 'Write 3 to 4 short timestamped paragraphs.';
  }

  if (durationSeconds < 900) {
    return 'Write 4 to 6 short timestamped paragraphs.';
  }

  return 'Write 6 to 8 short timestamped paragraphs.';
}

function chunkTranscriptByCharacters(transcript, maxChars = 6500) {
  const lines = String(transcript || '').split('\n').filter(Boolean);
  const chunks = [];
  let current = '';

  for (const line of lines) {
    if ((current + '\n' + line).length > maxChars && current.trim()) {
      chunks.push(current.trim());
      current = line;
    } else {
      current += '\n' + line;
    }
  }

  if (current.trim()) chunks.push(current.trim());
  return chunks;
}

async function summarizeOneTranscriptChunk(chunk, language, summaryType, chunkLabel) {
  const targetLanguage = languageDisplayName(language);
  const isBullets = summaryType === 'bullets';

  const prompt = isBullets
    ? `
You are summarizing part ${chunkLabel} of a long video.

Output language: ${targetLanguage}

Format:
- Bullet points only.
- Every bullet must start with a timestamp like ⏱ 4:30.
- Keep only important points from this part.
- Use **bold** for important keywords.
- Maximum 5 to 7 bullets for this part.

Transcript part:
${chunk}
`
    : `
You are summarizing part ${chunkLabel} of a long video.

Output language: ${targetLanguage}

Format:
Write short paragraph-style information, not bullets.
Each paragraph must start with a timestamp like ⏱ 4:30.
Use 1 to 3 short paragraphs for this part depending on useful content.
Each paragraph should have 2 to 3 sentences.
Do not use bullet points, numbered lists, or headings.
Use **bold** only for important keywords.

Transcript part:
${chunk}
`;

  const raw = await generateText({
    messages: [
      {
        role: 'system',
        content: isBullets
          ? 'Return bullet points only.'
          : 'Return paragraph format only. Do not use bullets or numbered lists.'
      },
      { role: 'user', content: prompt }
    ],
    temperature: 0.08,
    maxTokens: isBullets ? 1000 : 1200
  });

  return isBullets ? raw : cleanBriefInfoOutput(raw);
}

function mergePartialSummaries(partials, language, summaryType) {
  // IMPORTANT:
  // For long videos, do NOT ask the API to rewrite/merge everything again.
  // A final merge call can hit max_tokens and stop halfway.
  // Instead, join the already completed chunk summaries safely.
  const cleaned = partials
    .map((part) => String(part || '').trim())
    .filter(Boolean);

  if (summaryType === 'bullets') {
    return cleaned.join('\n\n');
  }

  return cleanBriefInfoOutput(cleaned.join('\n\n'));
}


async function summarizeWithTimestamps(transcript, language, summaryType) {
  const chunks = chunkTranscriptByCharacters(transcript, 5000);

  console.log(`[Summary] Transcript chunks=${chunks.length}`);

  // For normal videos, use the existing single-pass path through the chunk helper.
  if (chunks.length === 1) {
    return await summarizeOneTranscriptChunk(chunks[0], language, summaryType, '1/1');
  }

  // For large videos, summarize in parts to avoid context/token overload.
  const partials = [];

  for (let i = 0; i < chunks.length; i++) {
    console.log(`[Summary] Summarizing chunk ${i + 1}/${chunks.length}`);
    const partial = await summarizeOneTranscriptChunk(chunks[i], language, summaryType, `${i + 1}/${chunks.length}`);
    if (partial && partial.trim()) {
      partials.push(partial.trim());
    }
  }

  console.log('[Summary] Joining partial summaries without final rewrite to avoid cutoff');
  return mergePartialSummaries(partials, language, summaryType);
}

app.post('/api/check-video-support', async (req, res) => {
  const { url, language } = req.body;

  if (!url || !url.trim()) {
    return res.status(400).json({ error: 'URL is required.' });
  }

  const videoId = extractYouTubeId(url);

  if (!videoId) {
    return res.json({
      isYouTube: false,
      supported: true,
      message: 'This is not a YouTube video link. Normal webpage analysis can continue.'
    });
  }

  try {
    const targetLanguage = language || 'English';
    const transcript = await fetchYouTubeTranscript(videoId, targetLanguage);

    if (transcript.ok) {
      setCachedTranscript(videoId, targetLanguage, transcript);

      return res.json({
        isYouTube: true,
        supported: true,
        message: '✅ This video has enough transcript data. Fast timestamp summary can be generated.',
        meta: {
          captionCount: transcript.captionCount,
          transcriptLanguageUsed: transcript.langUsed
        }
      });
    }

    const reason = transcript.tooShort
      ? `Only ${transcript.captionCount || 1} caption line(s) are accessible.`
      : 'No accessible captions/transcript were found.';

    return res.json({
      isYouTube: true,
      supported: false,
      message:
        `⚠️ This video cannot generate a complete timestamp summary because YouTube is not providing enough transcript/caption data.\n\n${reason}\n\nPlease try another video with captions/transcript enabled.`
    });
  } catch (error) {
    return res.status(500).json({ error: 'Video support check failed: ' + error.message });
  }
});

app.post('/api/analyze', async (req, res) => {
  const { type, content, language, summaryType } = req.body;

  if (!content || !content.trim()) {
    return res.status(400).json({ error: 'Input cannot be empty.' });
  }

  const targetLanguage = language || 'English';

  try {
    if (type === 'url') {
      const videoId = extractYouTubeId(content);

      if (videoId) {
        let transcript = getCachedTranscript(videoId, targetLanguage);

        if (!transcript) {
          transcript = await fetchYouTubeTranscript(videoId, targetLanguage);
        } else {
          console.log('[Analyze] Using cached transcript from support check.');
        }

        if (!transcript.ok) {
          const reason = transcript.tooShort
            ? `Only ${transcript.captionCount || 1} caption line(s) are accessible.`
            : 'No accessible captions/transcript were found.';

          return res.status(422).json({
            error:
              `⚠️ This video cannot generate a complete timestamp summary because YouTube is not providing enough transcript/caption data.\n\n${reason}\n\nPlease try another video with captions/transcript enabled.`
          });
        }

        const summary = await summarizeWithTimestamps(transcript.text, targetLanguage, summaryType);
        return res.json({ data: summary || 'No analysis generated.' });
      }

      const webpageText = await scrapeGeneralWebpage(content);

      if (!webpageText || webpageText.trim().length < 40) {
        return res.status(400).json({ error: 'No readable text content found.' });
      }

      const textSummary = await generateText({
        messages: [{
          role: 'user',
          content: `Summarize this webpage in ${languageDisplayName(targetLanguage)}. Keep it concise and use **bold** for important terms.\n\n${webpageText}`
        }],
        temperature: 0.15,
        maxTokens: SUMMARY_MAX_TOKENS
      });

      return res.json({ data: textSummary || 'No analysis generated.' });
    }

    return res.status(400).json({ error: 'Unsupported input type.' });
  } catch (error) {
    console.error('[Analyze Error]', error);
    const status = error.statusCode || 500;
    return res.status(status).json({ error: 'Server processing issue: ' + error.message });
  }
});

app.post('/api/chat', async (req, res) => {
  const { message, contextSummary, chatHistory } = req.body;

  try {
    const compactHistory = (chatHistory || []).slice(-6);

    const messages = [
      {
        role: 'system',
        content: `Answer using the given summary context. Be concise.\n\nSummary Context:\n${String(contextSummary || '').slice(0, 6000)}`
      }
    ];

    compactHistory.forEach((msg) => {
      messages.push({
        role: msg.sender === 'user' ? 'user' : 'assistant',
        content: msg.text
      });
    });

    messages.push({ role: 'user', content: message });

    const reply = await generateText({
      messages,
      temperature: 0.5,
      maxTokens: CHAT_MAX_TOKENS
    });

    return res.json({ reply: reply || "I couldn't process that response." });
  } catch (error) {
    const status = error.statusCode || 500;
    return res.status(status).json({ error: 'Chat processing issue: ' + error.message });
  }
});

app.listen(port, () => {
  console.log(`Server online with Fast Cerebras Timestamp Engine on port ${port}`);
});
