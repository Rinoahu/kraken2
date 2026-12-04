/*
 * Copyright 2013-2023, Derrick Wood <dwood@cs.jhu.edu>
 *
 * This file is part of the Kraken 2 taxonomic sequence classification system.
 */

#ifndef KRAKEN2_MMAP_FILE_H_
#define KRAKEN2_MMAP_FILE_H_

#include "kraken2_headers.h"

namespace kraken2 {
  class MMapFile {
    public:
      MMapFile();
      MMapFile(MMapFile &&o) {
        valid_ = o.valid_;
        o.valid_ = false;
        fd_ = o.fd_;
        o.fd_ = -1;
        fptr_ = o.fptr_;
        o.fptr_ = NULL;
        filesize_ = o.filesize_;
        o.filesize_ = 0;
      };
    ~MMapFile();
    void OpenFile(const std::string &filename, int mode = O_RDONLY, int map_flags = -1, int prot_flags = -1, size_t size = 0);
    void OpenFile(const char *filename, int mode = O_RDONLY, int map_flags = -1, int prot_flags = -1, size_t size = 0);

    char *fptr();
    size_t filesize();

    // Prefault the whole mapping into the page cache: issues an
    // MADV_WILLNEED readahead hint, then has a team of threads touch one
    // address per page so the kernel faults pages in concurrently. File-backed
    // pages faulted this way live in the (shared) page cache, so all
    // processes mapping the file benefit. Pages that cannot be held in RAM
    // are the ones the kernel evicts (clean file pages are droppable), i.e.
    // the cache keeps as much of the file as RAM allows. Enabled by default;
    // set K2_MMAP_PREFAULT=0 to skip, K2_MMAP_PREFAULT_THREADS=N to override
    // the thread count (default: OpenMP max threads, capped at 16).
    void LoadFile();
    void SyncFile();
    void CloseFile();

    private:
    MMapFile(const MMapFile &rhs);
    MMapFile& operator=(const MMapFile &rhs);

    bool valid_;
    int fd_;
    int prot_flags_;
    int map_flags_;
    char *fptr_;
    size_t filesize_;
  };
}

#endif
