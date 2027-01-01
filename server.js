import crypto from 'node:crypto';
import path from 'node:path';
import express from 'express';
import multer from 'multer';
import { getDocumentProxy, extractText } from 'unpdf';
import { pipeline } from '@huggingface/transformers';
import Groq from 'groq-sdk';
import { PDFDocument } from 'pdf-lib';
import fs from 'node:fs/promises';
import os from 'node:os';
import { promisify } from 'node:util';
import { execFile } from 'node:child_process';
import { createWriteStream } from 'node:fs';
import JSZip from 'jszip';
import helmet from 'helmet';
import { rateLimit } from 'express-rate-limit';

const execFileAsync = promisify(execFile);

// ---------- Settings: the key comes from .env (or Render's Environment settings) ----------
const GROQ_API_KEY = process.env.GROQ_API_KEY;
const PORT = process.env.PORT || 3000;

// The embedding model loads once, the first time it is needed
let embedder = null;
async function toNumbers(texts) {
  if (!embedder) embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
  const numbers = [];
  for (let i = 0; i < texts.length; i += 32) {
    // 32 chunks at a time, so big PDFs don't use too much memory
    const output = await embedder(texts.slice(i, i + 32), { pooling: 'mean', normalize: true });
    numbers.push(...output.tolist());
  }
  return numbers;
}

function distance(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return 1 - dot; // 0 = same meaning, 2 = opposite meaning
}

// Every PDF gets its own store, so chunks from different PDFs never mix.
// Each PDF is read, cut and stored only once, then kept here.
const prepared = new Map();

const CACHE_TTL = 30 * 60 * 1000; // 30 minutes

setInterval(() => {
  const now = Date.now();

  for (const [fileId, item] of prepared.entries()) {
    if (now - item.createdAt > CACHE_TTL) {
      prepared.delete(fileId);
    }
  }
}, 5 * 60 * 1000);

// ---------- Steps 4, 5, 6: read, cut, store (done once per PDF) ----------
async function prepare(pdfBytes) {
  // STEP 4: READ the PDF
  const pdf = await getDocumentProxy(new Uint8Array(pdfBytes));
  const { totalPages, text } = await extractText(pdf, { mergePages: true });

  // STEP 5: CUT into chunks
  // Short text (like story.pdf): 100 characters, 20 overlap. Real PDFs: 1000 characters, 200 overlap.
  const [size, step] = text.length < 3000 ? [100, 80] : [1000, 800];
  const chunks = [];
  for (let i = 0; i < text.length; i += step) {
    chunks.push(text.slice(i, i + size));
  }

  // STEP 6: STORE (turn each chunk into embeddings and keep them)
  const vectors = chunks.length ? await toNumbers(chunks) : [];
  const store = chunks.map((chunk, i) => ({ id: i, text: chunk, numbers: vectors[i] }));

  return { pages: totalPages, characters: text.length, chunks, store };
}

// ---------- Steps 7 and 8: search, then ask ----------
async function ask(question, store) {
  // STEP 7: SEARCH (find the closest chunks, no AI yet)
  const [questionNumbers] = await toNumbers([question]);
  const found = store
    .map((item) => ({ text: item.text, distance: distance(questionNumbers, item.numbers) }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 3);
  const picked = found.slice(0, 2).map((f) => f.text);

  // STEP 8: ASK (send only the picked chunks + question to the LLM)
  const notes = picked.join('\n\n');
  const prompt = `Answer ONLY using these notes.
If the answer is not in the notes, say "Not in your notes."

Notes:
${notes}

Question: ${question}`;

  try {
    const ai = new Groq({ apiKey: GROQ_API_KEY });
    const response = await ai.chat.completions.create({
      model: 'openai/gpt-oss-20b',
      messages: [{ role: 'user', content: prompt }],
    });
    return { question, answer: response.choices[0].message.content, error: false, found };
  } catch {
    return {
      question,
      answer: "Couldn't reach the AI. Check that GROQ_API_KEY is set correctly in your .env file.",
      error: true,
      found,
    };
  }
}

// ---------- The web server ----------
const app = express();

app.disable('x-powered-by');

app.use(helmet({
  contentSecurityPolicy: false
}));

app.use(express.json({
  limit: '32kb'
}));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 20 * 1024 * 1024,
    files: 20,
    fields: 10
  }
});

// General API rate limit
const apiLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  limit: 120,
  standardHeaders: 'draft-8',
  legacyHeaders: false,
  message: {
    message: 'Too many requests. Please try again later.'
  }
});

// Expensive PDF processing rate limit
const uploadLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  limit: 10,
  standardHeaders: 'draft-8',
  legacyHeaders: false,
  message: {
    message: 'Too many file uploads. Please try again after 15 minutes.'
  }
});

// AI question rate limit
const askLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  limit: 30,
  standardHeaders: 'draft-8',
  legacyHeaders: false,
  message: {
    message: 'Too many questions. Please try again later.'
  }
});

app.use('/api', apiLimiter);

app.use(express.static(
  path.join(import.meta.dirname, 'public')
));

app.post('/api/upload', uploadLimiter, upload.single('pdf'), async (req, res) => {
  if (!req.file) return res.status(400).json({ message: 'Please choose a PDF file.' });
  if (req.file.buffer.subarray(0, 5).toString() !== '%PDF-') {
    return res.status(400).json({
      message: 'Please upload a valid PDF file.'
    });
  }

  // Chat PDF page limit
  try {
    const pdfDoc = await PDFDocument.load(req.file.buffer);
    const totalPages = pdfDoc.getPageCount();

    if (totalPages > 200) {
      return res.status(400).json({
        message: 'PDF must contain 200 pages or fewer.'
      });
    }
  } catch {
    return res.status(400).json({
      message: 'Unable to read this PDF file.'
    });
  }
  try {
    const fileId = crypto.createHash('md5').update(req.file.buffer).digest('hex').slice(0, 16);
    if (!prepared.has(fileId)) {
      const preparedPdf = await prepare(req.file.buffer);

      prepared.set(fileId, {
        ...preparedPdf,
        createdAt: Date.now()
      });
      if (prepared.size > 20) prepared.delete(prepared.keys().next().value); // keep memory small
    }
    const p = prepared.get(fileId);
    res.json({
      fileId,
      pages: p.pages,
      characters: p.characters,
      totalChunks: p.chunks.length,
      stored: p.store.length,
      chunks: p.chunks.slice(0, 50),
    });
  } catch {
    res.status(400).json({ message: "Couldn't read this file. Make sure it is a real PDF." });
  }
});

app.post('/api/ask', askLimiter, async (req, res) => {
  try {
    const { fileId, question } = req.body || {};

    if (typeof fileId !== 'string' || !/^[a-f0-9]{16}$/.test(fileId)) {
      return res.status(400).json({
        message: 'Invalid PDF session. Please upload your PDF again.'
      });
    }

    if (typeof question !== 'string' || !question.trim()) {
      return res.status(400).json({
        message: 'Please enter a question.'
      });
    }

    if (question.length > 2000) {
      return res.status(400).json({
        message: 'Question must be 2000 characters or less.'
      });
    }

    if (!GROQ_API_KEY) {
      return res.status(503).json({
        message: 'AI service is not configured.'
      });
    }

    const p = prepared.get(fileId);

    if (!p) {
      return res.status(400).json({
        message: 'Please upload the PDF again.'
      });
    }

    const result = await ask(question.trim(), p.store);
    return res.json(result);

  } catch (error) {
    console.error('Ask API error:', error);

    return res.status(500).json({
      message: 'Unable to process your question. Please try again.'
    });
  }
});


app.post('/api/merge-pdf', uploadLimiter, (req, res) => {
  const mergeUpload = upload.array('pdfs', 10);

  mergeUpload(req, res, async (uploadError) => {
    if (uploadError) {
      return res.status(400).json({
        message: uploadError.message || 'PDF upload failed.'
      });
    }

    if (!req.files || req.files.length < 2) {
      return res.status(400).json({
        message: 'Please select at least 2 PDF files.'
      });
    }

    try {
      const mergedPdf = await PDFDocument.create();
      let totalPages = 0;
      const MAX_MERGED_PAGES = 200;

      for (const file of req.files) {
        // Check that the uploaded file is actually a PDF
        if (file.buffer.subarray(0, 5).toString() !== '%PDF-') {
          return res.status(400).json({
            message: `${file.originalname} is not a valid PDF file.`
          });
        }

        const sourcePdf = await PDFDocument.load(file.buffer);

        totalPages += sourcePdf.getPageCount();

        if (totalPages > MAX_MERGED_PAGES) {
          return res.status(400).json({
            message: 'Combined PDF must contain 200 pages or fewer.'
          });
        }

        const pages = await mergedPdf.copyPages(
          sourcePdf,
          sourcePdf.getPageIndices()
        );

        for (const page of pages) {
          mergedPdf.addPage(page);
        }
      }

      const mergedBytes = await mergedPdf.save();

      res.setHeader('Content-Type', 'application/pdf');
      res.setHeader(
        'Content-Disposition',
        'attachment; filename="merged-document.pdf"'
      );

      return res.send(Buffer.from(mergedBytes));

    } catch (error) {
      console.error('Merge PDF error:', error);

      return res.status(400).json({
        message: 'Could not merge these PDFs. Check that all files are valid and not password-protected.'
      });
    }
  });
});

// ---------- Split PDF ----------
app.post('/api/split-pdf', uploadLimiter, (req, res) => {
  const splitUpload = upload.single('pdf');

  splitUpload(req, res, async (uploadError) => {
    if (uploadError) {
      return res.status(400).json({
        message: uploadError.message || 'PDF upload failed.'
      });
    }

    if (!req.file) {
      return res.status(400).json({
        message: 'Please select a PDF file.'
      });
    }

    try {
      if (req.file.buffer.subarray(0, 5).toString() !== '%PDF-') {
        return res.status(400).json({
          message: 'Please upload a valid PDF file.'
        });
      }

      const pageRanges = String(req.body.pageRanges || '').trim();

      if (!pageRanges) {
        return res.status(400).json({
          message: 'Please enter the page numbers.'
        });
      }

      const sourcePdf = await PDFDocument.load(req.file.buffer);
      const totalPages = sourcePdf.getPageCount();

      // Accept formats like 1,3,5-8
      const selectedPages = new Set();

      for (const part of pageRanges.split(',')) {
        const value = part.trim();

        if (/^\d+$/.test(value)) {
          const page = Number(value);

          if (page < 1 || page > totalPages) {
            return res.status(400).json({
              message: `Page ${page} is outside the PDF page range (1-${totalPages}).`
            });
          }

          selectedPages.add(page - 1);

        } else if (/^\d+\s*-\s*\d+$/.test(value)) {
          const [start, end] = value.split('-').map(Number);

          if (
            start < 1 ||
            end > totalPages ||
            start > end
          ) {
            return res.status(400).json({
              message: `Invalid page range: ${value}. PDF has ${totalPages} pages.`
            });
          }

          for (let page = start; page <= end; page++) {
            selectedPages.add(page - 1);
          }

        } else {
          return res.status(400).json({
            message: `Invalid page format: ${value}. Use 1,3,5-8.`
          });
        }
      }

      const pageIndices = [...selectedPages].sort((a, b) => a - b);

      if (pageIndices.length === 0) {
        return res.status(400).json({
          message: 'Please select at least one page.'
        });
      }

      const newPdf = await PDFDocument.create();

      const copiedPages = await newPdf.copyPages(
        sourcePdf,
        pageIndices
      );

      copiedPages.forEach((page) => newPdf.addPage(page));

      const pdfBytes = await newPdf.save();

      res.setHeader('Content-Type', 'application/pdf');
      res.setHeader(
        'Content-Disposition',
        'attachment; filename="split-pages.pdf"'
      );

      return res.send(Buffer.from(pdfBytes));

    } catch (error) {
      console.error('Split PDF error:', error);

      return res.status(400).json({
        message: 'Could not split this PDF. Check that the file is valid and not password-protected.'
      });
    }
  });
});

// ---------- Compress PDF ----------
app.post('/api/compress-pdf', uploadLimiter, (req, res) => {
  const compressUpload = upload.single('pdf');

  compressUpload(req, res, async (uploadError) => {
    if (uploadError) {
      return res.status(400).json({
        message: uploadError.message || 'PDF upload failed.'
      });
    }

    if (!req.file) {
      return res.status(400).json({
        message: 'Please select a PDF file.'
      });
    }

    if (req.file.buffer.subarray(0, 5).toString() !== '%PDF-') {
      return res.status(400).json({
        message: 'Please upload a valid PDF file.'
      });
    }

    // Protect server from extremely large PDFs.
    const pdfDoc = await PDFDocument.load(req.file.buffer);
    const totalPages = pdfDoc.getPageCount();

    if (totalPages > 200) {
      return res.status(400).json({
        message: 'PDF must contain 200 pages or fewer for compression.'
      });
    }

    let tempDir;

    try {
      tempDir = await fs.mkdtemp(
        path.join(os.tmpdir(), 'docuchat-compress-')
      );

      const inputPath = path.join(tempDir, 'input.pdf');
      const outputPath = path.join(tempDir, 'compressed.pdf');

      await fs.writeFile(inputPath, req.file.buffer);

      const ghostscript = process.platform === 'win32'
        ? 'gswin64c'
        : 'gs';

      await execFileAsync(
        ghostscript,
        [
          '-sDEVICE=pdfwrite',
          '-dCompatibilityLevel=1.4',
          '-dPDFSETTINGS=/ebook',
          '-dNOPAUSE',
          '-dQUIET',
          '-dBATCH',
          `-sOutputFile=${outputPath}`,
          inputPath
        ],
        { timeout: 120000, maxBuffer: 10 * 1024 * 1024 }
      );

      const compressedBuffer = await fs.readFile(outputPath);

      if (!compressedBuffer.length) {
        throw new Error('Compressed PDF is empty.');
      }

      res.setHeader('Content-Type', 'application/pdf');
      res.setHeader(
        'Content-Disposition',
        'attachment; filename="compressed.pdf"'
      );

      return res.send(compressedBuffer);

    } catch (error) {
      console.error('Compress PDF error:', error);

      return res.status(500).json({
        message: 'Compression failed. Check that Ghostscript is installed and the PDF is valid.'
      });

    } finally {
      if (tempDir) {
        await fs.rm(tempDir, { recursive: true, force: true })
          .catch(() => { });
      }
    }
  });
});


app.post('/api/pdf-to-image', uploadLimiter, upload.single('pdf'), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ message: 'Please choose a PDF file.' });
  }

  // Confirm that the uploaded file is a PDF.
  // Protect server from extremely large PDFs.
  const pdfDoc = await PDFDocument.load(req.file.buffer);
  const totalPages = pdfDoc.getPageCount();

  if (totalPages > 100) {
    return res.status(400).json({
      message: 'PDF must contain 100 pages or fewer.'
    });
  }

  let tempDir;

  try {
    tempDir = await fs.mkdtemp(
      path.join(os.tmpdir(), 'docuchat-images-')
    );

    const inputPath = path.join(tempDir, 'input.pdf');
    const outputDir = path.join(tempDir, 'images');
    const zipPath = path.join(tempDir, 'pdf-images.zip');

    await fs.mkdir(outputDir);
    await fs.writeFile(inputPath, req.file.buffer);

    const ghostscript =
      process.env.GHOSTSCRIPT_PATH ||
      (process.platform === 'win32' ? 'gswin64c' : 'gs');

    const outputPattern = path.join(outputDir, 'page-%03d.png');

    await execFileAsync(
      ghostscript,
      [
        '-sDEVICE=png16m',
        '-r150',
        '-dTextAlphaBits=4',
        '-dGraphicsAlphaBits=4',
        '-dNOPAUSE',
        '-dQUIET',
        '-dBATCH',
        '-dSAFER',
        `-sOutputFile=${outputPattern}`,
        inputPath
      ],
      {
        timeout: 180000,
        maxBuffer: 10 * 1024 * 1024
      }
    );

    // Put all converted PNG pages into one ZIP file.
    const zip = new JSZip();

    const imageFiles = await fs.readdir(outputDir);

    if (imageFiles.length === 0) {
      throw new Error('No images were generated from this PDF.');
    }

    for (const imageFile of imageFiles) {
      const imagePath = path.join(outputDir, imageFile);
      const imageBuffer = await fs.readFile(imagePath);

      zip.file(imageFile, imageBuffer);
    }

    const zipBuffer = await zip.generateAsync({
      type: 'nodebuffer',
      compression: 'DEFLATE',
      compressionOptions: {
        level: 6
      }
    });

    await fs.writeFile(zipPath, zipBuffer);

    res.download(zipPath, 'pdf-images.zip', async (error) => {
      await fs.rm(tempDir, {
        recursive: true,
        force: true
      });

      if (error) {
        console.error('PDF to Image download error:', error);
      }
    });

  } catch (error) {
    console.error('PDF to Image error:', error);
    console.error('Error message:', error.message);
    console.error('Error code:', error.code);
    console.error('Error stderr:', error.stderr);

    if (tempDir) {
      await fs.rm(tempDir, {
        recursive: true,
        force: true
      }).catch(() => { });
    }

    if (!res.headersSent) {
      res.status(500).json({
        message: 'PDF conversion failed. Please try another PDF.'
      });
    }
  }
});


app.post('/api/image-to-pdf', uploadLimiter, upload.array('images', 20), async (req, res) => {
  if (!req.files || req.files.length === 0) {
    return res.status(400).json({
      message: 'Please upload at least one JPG or PNG image.'
    });
  }

  // Maximum combined image upload size: 50 MB
  const totalUploadSize = req.files.reduce(
    (total, file) => total + file.size,
    0
  );

  if (totalUploadSize > 50 * 1024 * 1024) {
    return res.status(400).json({
      message: 'Total image size must be 50 MB or less.'
    });
  }

  try {
    const pdfDoc = await PDFDocument.create();

    const pageWidth = 595.28;  // A4 width in points
    const pageHeight = 841.89; // A4 height in points
    const margin = 30;

    for (const file of req.files) {
      const buffer = file.buffer;

      let image;

      // Check actual file signature instead of trusting filename.
      const isJpeg =
        buffer.length >= 3 &&
        buffer[0] === 0xff &&
        buffer[1] === 0xd8 &&
        buffer[2] === 0xff;

      const isPng =
        buffer.length >= 8 &&
        buffer.subarray(0, 8).equals(
          Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])
        );

      if (isJpeg) {
        image = await pdfDoc.embedJpg(buffer);
      } else if (isPng) {
        image = await pdfDoc.embedPng(buffer);
      } else {
        return res.status(400).json({
          message: `Unsupported image format: ${file.originalname}. Use JPG or PNG.`
        });
      }

      const dimensions = image.scale(1);

      const availableWidth = pageWidth - margin * 2;
      const availableHeight = pageHeight - margin * 2;

      const scale = Math.min(
        availableWidth / dimensions.width,
        availableHeight / dimensions.height
      );

      const imageWidth = dimensions.width * scale;
      const imageHeight = dimensions.height * scale;

      const page = pdfDoc.addPage([pageWidth, pageHeight]);

      page.drawImage(image, {
        x: (pageWidth - imageWidth) / 2,
        y: (pageHeight - imageHeight) / 2,
        width: imageWidth,
        height: imageHeight
      });
    }

    const pdfBytes = await pdfDoc.save();

    res.setHeader('Content-Type', 'application/pdf');
    res.setHeader(
      'Content-Disposition',
      'attachment; filename="images-to-pdf.pdf"'
    );

    res.send(Buffer.from(pdfBytes));

  } catch (error) {
    console.error('Image to PDF error:', error);

    if (!res.headersSent) {
      res.status(500).json({
        message: 'Could not create PDF. Please check your images and try again.'
      });
    }
  }
});

// Global error handler
app.use((err, req, res, next) => {
  console.error('Server error:', err.message);

  if (err instanceof multer.MulterError) {
    return res.status(400).json({
      message: err.code === 'LIMIT_FILE_SIZE'
        ? 'File size must be 20MB or less.'
        : 'Upload limit exceeded. Please check your files.'
    });
  }

  if (res.headersSent) {
    return next(err);
  }

  return res.status(500).json({
    message: 'Something went wrong. Please try again.'
  });
});


app.listen(PORT, (error) => {
  if (error) {
    console.error(`Port ${PORT} is busy: the app is probably already running. Press Ctrl+C in that terminal, or just open the Ports tab.`);
    process.exit(1);
  }
  console.log(`Open http://localhost:${PORT}`);
});