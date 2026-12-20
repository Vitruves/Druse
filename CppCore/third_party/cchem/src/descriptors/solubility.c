#include "qsar.h"

void descriptors_register_solubility(void) {
    const descriptor_def_t def = {
        .name = "CLogS", .description = "Predicted aqueous solubility (log mol/L)",
        .category = DESC_CATEGORY_PROPERTIES, .value_type = DESC_VALUE_DOUBLE,
        .compute = qsar_logs
    };
    descriptor_register(&def);
}
