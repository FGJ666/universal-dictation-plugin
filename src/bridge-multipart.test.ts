/** Unit tests for the bridge's minimal multipart/form-data parser. */
import { describe, it, expect } from "vitest";
import { parseMultipart, textField, MultipartError } from "./bridge.ts";

const BOUNDARY = "----WebKitFormBoundary7MA4YWxkTrZu0gW";
const CONTENT_TYPE = `multipart/form-data; boundary=${BOUNDARY}`;

interface PartSpec {
  name: string;
  filename?: string;
  contentType?: string;
  data: Buffer | string;
}

/** Build a well-formed multipart body in the given part order. */
function buildMultipart(parts: PartSpec[], boundary = BOUNDARY): Buffer {
  const chunks: Buffer[] = [];
  for (const part of parts) {
    chunks.push(Buffer.from(`--${boundary}\r\n`, "utf8"));
    let disposition = `Content-Disposition: form-data; name="${part.name}"`;
    if (part.filename !== undefined) disposition += `; filename="${part.filename}"`;
    chunks.push(Buffer.from(`${disposition}\r\n`, "utf8"));
    if (part.contentType) chunks.push(Buffer.from(`Content-Type: ${part.contentType}\r\n`, "utf8"));
    chunks.push(Buffer.from("\r\n", "utf8"));
    chunks.push(Buffer.isBuffer(part.data) ? part.data : Buffer.from(part.data, "utf8"));
    chunks.push(Buffer.from("\r\n", "utf8"));
  }
  chunks.push(Buffer.from(`--${boundary}--\r\n`, "utf8"));
  return Buffer.concat(chunks);
}

const hostParts = (fileData: Buffer | string = "RIFF....WAVE"): PartSpec[] => [
  { name: "file", filename: "dictation.wav", contentType: "audio/wave", data: fileData },
  { name: "model", data: "" },
  { name: "response_format", data: "json" },
];

describe("parseMultipart", () => {
  it("parses the host's field order (file, model, response_format)", () => {
    const body = buildMultipart(hostParts("PCMBYTES"));
    const parts = parseMultipart(body, CONTENT_TYPE);
    expect(parts).toHaveLength(3);
    expect(parts[0]?.name).toBe("file");
    expect(parts[0]?.filename).toBe("dictation.wav");
    expect(parts[0]?.data.toString("utf8")).toBe("PCMBYTES");
    expect(parts[1]?.name).toBe("model");
    expect(parts[1]?.data.toString("utf8")).toBe("");
    expect(parts[2]?.name).toBe("response_format");
    expect(parts[2]?.data.toString("utf8")).toBe("json");
  });

  it("handles fields before the file part (order variation)", () => {
    const body = buildMultipart([
      { name: "model", data: "whisper-small" },
      { name: "response_format", data: "json" },
      { name: "file", filename: "dictation.wav", data: "AUDIODATA" },
      { name: "language", data: "en" },
    ]);
    const parts = parseMultipart(body, CONTENT_TYPE);
    expect(parts.map((part) => part.name)).toEqual(["model", "response_format", "file", "language"]);
    expect(parts[2]?.data.toString("utf8")).toBe("AUDIODATA");
    expect(textField(parts, "language")).toBe("en");
  });

  it("handles fields after the file part (order variation)", () => {
    const body = buildMultipart([
      { name: "file", filename: "dictation.wav", data: "AUDIODATA" },
      { name: "language", data: "ru" },
      { name: "model", data: "gigaam" },
    ]);
    const parts = parseMultipart(body, CONTENT_TYPE);
    expect(parts.map((part) => part.name)).toEqual(["file", "language", "model"]);
    expect(textField(parts, "model")).toBe("gigaam");
  });

  it("preserves binary file bytes exactly (CRLF, NUL, 0xFF inside the payload)", () => {
    const binary = Buffer.from([0x52, 0x49, 0x46, 0x46, 0x00, 0x0d, 0x0a, 0xff, 0xfe, 0x00, 0x41]);
    const body = buildMultipart(hostParts(binary));
    const parts = parseMultipart(body, CONTENT_TYPE);
    expect(parts[0]?.data.equals(binary)).toBe(true);
  });

  it("skips boundary-looking bytes embedded in the payload when not a real delimiter", () => {
    // "--BOUNDARYjunk" is not followed by CRLF or "--", so it is not a delimiter.
    const payload = Buffer.from(`head--${BOUNDARY}junk tail\r\nmiddle`, "utf8");
    const body = buildMultipart(hostParts(payload));
    const parts = parseMultipart(body, CONTENT_TYPE);
    expect(parts[0]?.data.equals(payload)).toBe(true);
  });

  it("accepts an unquoted boundary in the Content-Type header", () => {
    const body = buildMultipart(hostParts("X"), "simpleboundary");
    const parts = parseMultipart(body, "multipart/form-data; boundary=simpleboundary");
    expect(parts[0]?.data.toString("utf8")).toBe("X");
  });

  it("accepts a quoted boundary with extra parameters", () => {
    const body = buildMultipart(hostParts("X"));
    const parts = parseMultipart(body, `multipart/form-data; boundary="${BOUNDARY}"; charset=utf-8`);
    expect(parts).toHaveLength(3);
  });

  it("accepts an empty file part", () => {
    const body = buildMultipart(hostParts(""));
    const parts = parseMultipart(body, CONTENT_TYPE);
    expect(parts[0]?.data).toHaveLength(0);
  });

  it("throws when the Content-Type has no boundary", () => {
    const body = buildMultipart(hostParts());
    expect(() => parseMultipart(body, "multipart/form-data")).toThrow(MultipartError);
    expect(() => parseMultipart(body, "")).toThrow(/boundary/i);
  });

  it("throws on a garbage body that does not contain the boundary", () => {
    const body = Buffer.from("this is not a multipart body at all", "utf8");
    expect(() => parseMultipart(body, CONTENT_TYPE)).toThrow(/boundary/i);
  });

  it("throws on an empty body", () => {
    expect(() => parseMultipart(Buffer.alloc(0), CONTENT_TYPE)).toThrow(MultipartError);
  });

  it("throws when a part has no header section", () => {
    const body = Buffer.from(`--${BOUNDARY}\r\nno-headers-here\r\n--${BOUNDARY}--\r\n`, "utf8");
    expect(() => parseMultipart(body, CONTENT_TYPE)).toThrow(/header/i);
  });

  it("throws when a part has no Content-Disposition name", () => {
    const body = Buffer.from(
      `--${BOUNDARY}\r\nContent-Type: text/plain\r\n\r\nvalue\r\n--${BOUNDARY}--\r\n`,
      "utf8",
    );
    expect(() => parseMultipart(body, CONTENT_TYPE)).toThrow(/Content-Disposition/i);
  });
});

describe("textField", () => {
  it("returns the trimmed value of a text field", () => {
    const parts = parseMultipart(buildMultipart(hostParts()), CONTENT_TYPE);
    expect(textField(parts, "model")).toBe("");
    expect(textField(parts, "response_format")).toBe("json");
  });

  it("returns an empty string for a missing field", () => {
    const parts = parseMultipart(buildMultipart(hostParts()), CONTENT_TYPE);
    expect(textField(parts, "language")).toBe("");
  });
});