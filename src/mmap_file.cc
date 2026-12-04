/*
 * Copyright 2013-2023, Derrick Wood <dwood@cs.jhu.edu>
 *
 * This file is part of the Kraken 2 taxonomic sequence classification system.
 */

#include "mmap_file.h"

using std::string;

namespace kraken2 {

MMapFile::MMapFile() {
  valid_ = false;
  fptr_ = NULL;
  filesize_ = 0;
  fd_ = -1;
  prot_flags_ = PROT_READ;
  map_flags_ = MAP_SHARED;
}

void MMapFile::OpenFile(const string &filename_str, int mode, int map_flags,
  int prot_flags, size_t size)
{
  const char *filename = filename_str.c_str();
  OpenFile(filename, mode, map_flags, prot_flags, size);
}

void MMapFile::OpenFile(const char *filename, int mode, int map_flags,
  int prot_flags, size_t size)
{
  if (mode & O_APPEND || (mode & O_ACCMODE) == O_WRONLY)
    errx(EX_SOFTWARE, "illegal mode passed to MMapFile");
  if (prot_flags < 0)
    prot_flags = (mode & O_ACCMODE) == O_RDONLY
                  ? PROT_READ
                  : PROT_READ | PROT_WRITE;
  if (map_flags < 0)
    // Map read-only files MAP_SHARED: kraken2 runs many classifier processes
    // against one database, and a shared read-only mapping guarantees the
    // pages live exactly once in the page cache and are shared by every
    // process. (MAP_PRIVATE read-only mappings usually share the page cache
    // too, but MAP_SHARED is the semantic match for "load once into shared
    // RAM".) For writable mappings keep the traditional default of MAP_SHARED.
    map_flags = MAP_SHARED;

  fd_ = open(filename, mode, 0666);
  if (fd_ < 0)
    err(EX_OSERR, "unable to open %s", filename);

  if (mode & O_CREAT) {
    if (lseek(fd_, size - 1, SEEK_SET) < 0)
      err(EX_OSERR, "unable to lseek (%s)", filename);
    if (write(fd_, "", 1) < 0)
      err(EX_OSERR, "write error (%s)", filename);
    filesize_ = size;
  }
  else {
    struct stat sb;
    if (fstat(fd_, &sb) < 0)
      err(EX_OSERR, "unable to fstat %s", filename);
    filesize_ = sb.st_size;
  }

  fptr_ = (char *) mmap(0, filesize_, prot_flags, map_flags, fd_, 0);
  if (fptr_ == MAP_FAILED) {
    err(EX_OSERR, "unable to mmap %s", filename);
  }
  prot_flags_ = prot_flags;
  map_flags_ = map_flags;
  valid_ = true;

  // Ask the kernel to start readahead immediately so that faults incurred by
  // LoadFile() (or by the classifier before LoadFile() is called) hit pages
  // already in flight. MADV_SEQUENTIAL is deliberately not used: after the
  // prefault the access pattern is random, and SEQUENTIAL would only inflate
  // the readahead window for no benefit. With MAP_POPULATE Linux faults the
  // whole mapping synchronously here; we prefer explicit prefaulting in
  // LoadFile() instead so the user keeps control and gets progress/threads.
#ifdef MADV_WILLNEED
  if ((prot_flags_ & PROT_WRITE) == 0)
    madvise(fptr_, filesize_, MADV_WILLNEED);
#endif
}

// How many threads to use for prefaulting. Reading pages in is I/O bound, so
// this can exceed the core-count-derived OpenMP default, but keep it modest
// so a single prefault doesn't starve co-tenants. Override with
// K2_MMAP_PREFAULT_THREADS.
static int prefault_thread_count() {
  const char *env = getenv("K2_MMAP_PREFAULT_THREADS");
  if (env && *env) {
    int n = atoi(env);
    if (n > 0) return n;
  }
#ifdef _OPENMP
  int n = omp_get_max_threads();
  if (n < 1) n = 1;
  if (n > 16) n = 16;
  return n;
#else
  return 8;
#endif
}

// Loads the file into OS page cache by faulting every page in.
//
// Rather than copying bytes to a scratch buffer (the old approach, which did
// not even fault the mapping), each thread sweeps a contiguous chunk of the
// address range touching one word per page. Concurrent faults keep many I/Os
// in flight (raising queue depth, which is what saturates modern block
// devices), while the static schedule keeps each thread's I/O mostly
// sequential. Pages faulted in here live in the page cache, which is shared
// by every process that maps the same file, so 10 kraken2 processes on one
// host pay the I/O cost only ~once.
//
// "As much as possible": clean file-backed pages can be dropped by the
// kernel under memory pressure, so if the mapping exceeds available RAM the
// oldest-touched pages are simply evicted and the run proceeds with whatever
// fits. There is no hard failure mode and no need to size anything by hand.
//
// Set K2_MMAP_PREFAULT=0 to skip the prefault (e.g. for one-off scans where
// the database is colder than the data you actually classify).
void MMapFile::LoadFile() {
  const char *env = getenv("K2_MMAP_PREFAULT");
  if (env && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0 ||
              strcmp(env, "no") == 0))
    return;
  if (! valid_ || fptr_ == NULL || filesize_ == 0)
    return;

  // Read-only mappings of databases are meant to be shared, fault everything
  // now rather than paying a major fault per 4KB on first touch later.
#ifdef MADV_WILLNEED
  madvise(fptr_, filesize_, MADV_WILLNEED);
#endif

  size_t page_size = (size_t) getpagesize();
  size_t n_pages = (filesize_ + page_size - 1) / page_size;
  int thread_ct = prefault_thread_count();

  // Each thread takes one contiguous span of pages so its fault pattern stays
  // sequential. Accumulate the touched bytes into an opaque sink so the
  // compiler cannot elide the loads; the kernel, not the register file, is
  // the destination we care about.
  size_t sink = 0;
  #pragma omp parallel for schedule(static) num_threads(thread_ct) reduction(|:sink)
  for (size_t p = 0; p < n_pages; p++) {
    sink |= (unsigned char) fptr_[p * page_size];
  }
  (void) sink;

  // The classification workload is random-access. Once the working set is
  // resident, speculative readahead on misses just wastes bandwidth.
#ifdef MADV_RANDOM
  madvise(fptr_, filesize_, MADV_RANDOM);
#endif
}

char * MMapFile::fptr() {
  return valid_ ? fptr_ : NULL;
}

size_t MMapFile::filesize() {
  return valid_ ? filesize_ : 0;
}

MMapFile::~MMapFile() {
  CloseFile();
}

void MMapFile::SyncFile() {
  if (! valid_)
    return;
  // Only shared, writable mappings can have dirty data to flush. Read-only
  // database mappings have nothing to sync, and msync() on them still makes
  // the kernel walk every page-table entry of what may be a hundreds-of-GB
  // mapping on every process exit — pure waste.
  if (map_flags_ == MAP_SHARED && (prot_flags_ & PROT_WRITE))
    msync(fptr_, filesize_, MS_SYNC);
}

void MMapFile::CloseFile() {
  if (! valid_)
    return;
  SyncFile();
  munmap(fptr_, filesize_);
  close(fd_);
  valid_ = false;
}

} // namespace
