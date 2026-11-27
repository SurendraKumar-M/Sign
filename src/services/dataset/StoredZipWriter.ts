const UTF8 = new TextEncoder();
const ZIP32_MAX = 0xffffffff;

interface ZipEntry {
  name: Uint8Array;
  checksum: number;
  size: number;
  localHeaderOffset: number;
}

export interface ZipByteSink {
  write(chunk: Uint8Array): Promise<void>;
}

const crcTable = (() => {
  const table = new Uint32Array(256);
  for (let index = 0; index < table.length; index += 1) {
    let value = index;
    for (let bit = 0; bit < 8; bit += 1) {
      value = (value & 1) === 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
    }
    table[index] = value >>> 0;
  }
  return table;
})();

function crc32(data: Uint8Array): number {
  let checksum = 0xffffffff;
  for (const byte of data) {
    checksum = (crcTable[(checksum ^ byte) & 0xff] ?? 0) ^ (checksum >>> 8);
  }
  return (checksum ^ 0xffffffff) >>> 0;
}

function write16(view: DataView, offset: number, value: number): void {
  view.setUint16(offset, value, true);
}

function write32(view: DataView, offset: number, value: number): void {
  view.setUint32(offset, value, true);
}

function joinChunks(chunks: readonly Uint8Array[]): Uint8Array {
  const byteLength = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const joined = new Uint8Array(byteLength);
  let offset = 0;
  for (const chunk of chunks) {
    joined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return joined;
}

export class StoredZipWriter {
  private readonly entries: ZipEntry[] = [];
  private offset = 0;
  private finished = false;
  private readonly sink: ZipByteSink;

  constructor(sink: ZipByteSink) {
    this.sink = sink;
  }

  async addFile(path: string, content: string): Promise<void> {
    if (this.finished) throw new Error('ZIP writer is already finalized.');
    if (
      path.length === 0 ||
      path.startsWith('/') ||
      path.split('/').some((part) => part === '..' || part.length === 0)
    ) {
      throw new Error('ZIP entry path is invalid.');
    }
    if (this.entries.length >= 0xffff) {
      throw new Error('Dataset export exceeds the ZIP32 entry limit.');
    }
    const name = UTF8.encode(path);
    const data = UTF8.encode(content);
    const checksum = crc32(data);
    const localHeaderOffset = this.offset;
    const header = new Uint8Array(30);
    const view = new DataView(header.buffer);
    write32(view, 0, 0x04034b50);
    write16(view, 4, 20);
    write16(view, 6, 0x0800);
    write16(view, 8, 0);
    write32(view, 14, checksum);
    write32(view, 18, data.byteLength);
    write32(view, 22, data.byteLength);
    write16(view, 26, name.byteLength);
    write16(view, 28, 0);
    await this.write(joinChunks([header, name, data]));
    this.entries.push({
      name,
      checksum,
      size: data.byteLength,
      localHeaderOffset,
    });
  }

  async finish(): Promise<void> {
    if (this.finished) throw new Error('ZIP writer is already finalized.');
    this.finished = true;
    const centralDirectoryOffset = this.offset;

    for (const entry of this.entries) {
      const header = new Uint8Array(46);
      const view = new DataView(header.buffer);
      write32(view, 0, 0x02014b50);
      write16(view, 4, 20);
      write16(view, 6, 20);
      write16(view, 8, 0x0800);
      write16(view, 10, 0);
      write32(view, 16, entry.checksum);
      write32(view, 20, entry.size);
      write32(view, 24, entry.size);
      write16(view, 28, entry.name.byteLength);
      write16(view, 30, 0);
      write16(view, 32, 0);
      write16(view, 34, 0);
      write16(view, 36, 0);
      write32(view, 38, 0);
      write32(view, 42, entry.localHeaderOffset);
      await this.write(joinChunks([header, entry.name]));
    }

    const centralDirectorySize = this.offset - centralDirectoryOffset;
    if (
      this.offset > ZIP32_MAX ||
      centralDirectoryOffset > ZIP32_MAX ||
      centralDirectorySize > ZIP32_MAX
    ) {
      throw new Error('Dataset export exceeds the ZIP32 4 GB size limit.');
    }

    const end = new Uint8Array(22);
    const view = new DataView(end.buffer);
    write32(view, 0, 0x06054b50);
    write16(view, 8, this.entries.length);
    write16(view, 10, this.entries.length);
    write32(view, 12, centralDirectorySize);
    write32(view, 16, centralDirectoryOffset);
    write16(view, 20, 0);
    await this.write(end);
  }

  private async write(chunk: Uint8Array): Promise<void> {
    if (this.offset + chunk.byteLength > ZIP32_MAX) {
      throw new Error('Dataset export exceeds the ZIP32 4 GB size limit.');
    }
    await this.sink.write(chunk);
    this.offset += chunk.byteLength;
  }
}
