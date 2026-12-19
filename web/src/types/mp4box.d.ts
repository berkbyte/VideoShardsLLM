declare module "mp4box" {
  export interface MP4BoxBuffer extends ArrayBuffer {
    fileStart: number;
  }

  export interface VideoTrack {
    id: number;
    codec: string;
    nb_samples: number;
    track_width: number;
    track_height: number;
  }

  export interface Movie {
    videoTracks: VideoTrack[];
  }

  export interface Sample {
    is_sync: boolean;
    cts: number;
    dts: number;
    duration: number;
    timescale: number;
    data: Uint8Array;
  }

  export interface BoxLike {
    write(stream: DataStream): void;
  }

  export interface SampleEntry {
    avcC?: BoxLike;
    hvcC?: BoxLike;
    vpcC?: BoxLike;
    av1C?: BoxLike;
  }

  export interface Trak {
    mdia?: {
      minf?: {
        stbl?: {
          stsd?: {
            entries?: SampleEntry[];
          };
        };
      };
    };
  }

  export class DataStream {
    static BIG_ENDIAN: boolean;
    buffer: ArrayBuffer;
    constructor(buffer?: ArrayBuffer, byteOffset?: number, endianness?: boolean);
  }

  export interface ISOFile {
    onError: (err: string) => void;
    onReady: (info: Movie) => void;
    onSamples: (trackId: number, user: unknown, samples: Sample[]) => void;
    getTrackById(id: number): Trak | undefined;
    setExtractionOptions(
      trackId: number,
      user?: unknown,
      options?: { nbSamples?: number }
    ): void;
    start(): void;
    appendBuffer(buf: MP4BoxBuffer): number;
    flush(): void;
    releaseUsedSamples(trackId: number, sampleNumber: number): void;
  }

  export function createFile(): ISOFile;
}
