#include "qsar.h"

void descriptors_register_logd74(void) {
    const descriptor_def_t def = {
        .name = "ccLogD74", .description = "Predicted distribution coefficient (local LOGD data)",
        .category = DESC_CATEGORY_PROPERTIES, .value_type = DESC_VALUE_DOUBLE,
        .compute = qsar_logd74
    };
    descriptor_register(&def);
}
