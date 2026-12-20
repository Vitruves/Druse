#ifndef CCHEM_QSAR_H
#define CCHEM_QSAR_H

#include "cchem/utils/descriptors.h"

cchem_status_t qsar_logp(const molecule_t* mol, descriptor_value_t* value);
cchem_status_t qsar_logd74(const molecule_t* mol, descriptor_value_t* value);
cchem_status_t qsar_logs(const molecule_t* mol, descriptor_value_t* value);

#endif
