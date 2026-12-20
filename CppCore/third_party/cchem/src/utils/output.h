#ifndef CCHEM_OUTPUT_H
#define CCHEM_OUTPUT_H

#include <stdbool.h>

bool output_same_file(const char* a, const char* b);
/* Use the temporary path when present, otherwise write directly to the device.
 * Finish every prepared output, passing false to discard a failed write. */
bool output_prepare(const char* destination, char** temporary);
bool output_finish(const char* destination, char* temporary, bool ok);

#endif
