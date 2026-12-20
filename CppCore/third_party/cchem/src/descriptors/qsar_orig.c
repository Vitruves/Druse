/* Original High-Value First-Principles QSAR/QSPR Descriptors (551 descriptors).
 *
 * Designed via iterative Bemis-Murcko scaffold-split discovery on XGBoost
 * across hydration thermodynamics, pH-7.4 lipophilicity, and receptor binding,
 * with zero ML weights, zero data leakage, strict atom-order/Kekule/explicit-H
 * invariance, shared fast_graph_t/gasteiger/Crippen caching, and ARM NEON SIMD:
 *
 *  1. Hammett-Taft Inductive Micro-pKa & Multi-pH Speciation (25)
 *  2. COSMO-2D (Neutral & pH-7.4), GB-2D Solvation, Lactam/Imide/Quinone V2,
 *     Hydration-Shell Water-Overlap & First-Principles Abraham LSER (62)
 *  3. Accessible Functional-Class Polar Surface AFPSA (12) & ChemSurf32 (32)
 *  4. Continuous 13-Pair Pharmacophore RDF (52) & 3-Pair CosmoRDF (9)
 *  5. 3-Point Continuous Pharmacophore Triangle Spectra TriRDF (21)
 *  6. 3-Zone Murcko Core / Linker / Terminal Decomposition Zone3 (21)
 *  7. Intrinsic 3D Classical-MDS Shape (11), Multipoles (5) & USRCAT-2D (32)
 *  8. Graph-Laplacian Effective Resistance via Cholesky (6) & ArRing Contrast (9)
 *  9. Warhead Local Micro-Environment (10), Electronic Surface (10) &
 *     Alpha-Steric Crowding / Peptidomimetic / Macrocycle Fit (16)
 * 10. Chemical-Field Autocorrelations & Cross-Lags (32), Continuous 1/2-Hop
 *     GIN/WL Substructure Spectra (24) & Pharmacophore Extrema Distances (14)
 * 11. 1-Hop Functional-Group Autocorrelations WL1_ATS (24), Chemical Motifs &
 *     Inter-Ring/Amide Lags (20), Chebyshev Graph-Fourier Bands GFT (18) &
 *     8-Class Typed Pair Distance Kernel SubPair (24)
 * 12. 4-Atom Chemical Topological Torsions (32), 3-Atom Stereoelectronic
 *     Triplets (16) & Size-Normalized Volume/Crowding Shells (14)
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cache.h"
#include "charges.h"
#include "chemistry.h"
#include "crippen.h"
#include "fast_linalg.h"
#include "properties.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define QORIG_STACK_ATOMS 128
#define QORIG_MAX_SPECTRAL 256
#define QORIG_PH_MAX_D 14
#define QORIG_CR_MAX_D 12

/* ============================================================================
 * Descriptor Enum (551 Descriptors)
 * ============================================================================ */

enum {
    /* 1. Hammett-Taft Micro-pKa & Multi-pH Speciation (25) */
    QO_MicroPKa_AcidMin = 0, QO_MicroPKa_BaseMax, QO_MicroPKa_AcidStrSum, QO_MicroPKa_BaseStrSum,
    QO_HH_NeutralFrac74, QO_HH_AnionFrac74, QO_HH_CationFrac74, QO_HH_NetCharge74, QO_HH_AbsCharge74,
    QO_HH_LogD74Shift, QO_HH_EstLogD74, QO_HH_Zwitterion74,
    QO_BaseSite_Shield, QO_BaseSite_PhiI, QO_AcidSite_Shield, QO_PermCatAndOxide,
    QO_HH_LogDShift_pH50, QO_HH_LogDShift_pH65, QO_HH_LogDShift_pH90, QO_HH_LogDSlope_74,
    QO_HH_EstLogD50, QO_HH_EstLogD65, QO_HH_EstLogD90, QO_Zwitterion_Prox, QO_IonSite_BornShield,

    /* 2. COSMO-2D (Neutral + pH74), GB-2D, Lactam/Imide V2, HydOverlap & LSER (62) */
    QO_COSMO2D_Sig_m30, QO_COSMO2D_Sig_m18, QO_COSMO2D_Sig_m08, QO_COSMO2D_Sig_00,
    QO_COSMO2D_Sig_p08, QO_COSMO2D_Sig_p18, QO_COSMO2D_Sig_p30,
    QO_COSMO2D_MisfitPos, QO_COSMO2D_MisfitNeg, QO_COSMO2D_HBDon, QO_COSMO2D_HBAcc,
    QO_COSMO2D_NonpolarFrac, QO_COSMO2D_HBSelfProd,
    QO_HBA_EffSum, QO_HBD_EffSum, QO_HBD_ExtSum, QO_FlexIMHB_Quench, QO_RigidHB_Coop,
    QO_HBA_EffMax, QO_HBD_EffMax, QO_QPi_AbsSum, QO_QPi_AbsMax,
    QO_GB2D_Self, QO_GB2D_SelfPi, QO_GB2D_Pair, QO_GB2D_Total, QO_Solv2D_Est,
    QO_HBConv1_Max, QO_HBConv1_Top2,
    QO_AromLactam_Pol, QO_Imide_Pol, QO_Quinone_Pol, QO_AromLactam_NCount,
    QO_LSER_HydEst, QO_PolyolOxide_Score,
    QO_GB2D_pH74_Self, QO_GB2D_pH74_Pair, QO_GB2D_pH74_Total, QO_GB2D_IonDelta,
    QO_COSMO74_MisfitPos, QO_COSMO74_MisfitNeg, QO_COSMO74_HBDon, QO_COSMO74_HBAcc, QO_Solv2D_Est_pH74,
    QO_HB_Overlap_d2, QO_HB_Overlap_d3, QO_HB_Overlap_d4,
    QO_IMHB_5Ring, QO_IMHB_6Ring, QO_IMHB_AromOrtho,
    QO_LSER_V_McGowan, QO_LSER_E_ExcessRefr, QO_LSER_S_BondDipSq, QO_LSER_S_PiPolz,
    QO_LSER_A_PolCH, QO_LSER_B_Phosphoryl,
    QO_Cavity_Dispersion, QO_Cavity_AreaTot, QO_Cavity_AreaNonpol, QO_Cavity_AreaPolar,
    QO_Cavity_PolarFrac, QO_Exposed_LogP,

    /* 3. AFPSA (12) + ChemSurf32 (32) = 44 */
    QO_AFPSA_OH_Aliph, QO_AFPSA_OH_AromAcid, QO_AFPSA_NH_AmineCat, QO_AFPSA_NH_AmideLactam,
    QO_AFPSA_NH_Arom, QO_AFPSA_CO_AmideLactam, QO_AFPSA_CO_KetoneEster, QO_AFPSA_O_EtherEster,
    QO_AFPSA_SO_SO2, QO_AFPSA_NO2_CN, QO_AFPSA_N_AromBase, QO_AFPSA_Halogen,
    QO_ChemSurf_00, QO_ChemSurf_01, QO_ChemSurf_02, QO_ChemSurf_03,
    QO_ChemSurf_04, QO_ChemSurf_05, QO_ChemSurf_06, QO_ChemSurf_07,
    QO_ChemSurf_08, QO_ChemSurf_09, QO_ChemSurf_10, QO_ChemSurf_11,
    QO_ChemSurf_12, QO_ChemSurf_13, QO_ChemSurf_14, QO_ChemSurf_15,
    QO_ChemSurf_16, QO_ChemSurf_17, QO_ChemSurf_18, QO_ChemSurf_19,
    QO_ChemSurf_20, QO_ChemSurf_21, QO_ChemSurf_22, QO_ChemSurf_23,
    QO_ChemSurf_24, QO_ChemSurf_25, QO_ChemSurf_26, QO_ChemSurf_27,
    QO_ChemSurf_28, QO_ChemSurf_29, QO_ChemSurf_30, QO_ChemSurf_31,

    /* 4. 13-Pair PhRDF (52) + 3-Pair CosmoRDF (9) = 61 */
    QO_PhRDF_BaseHyd_20, QO_PhRDF_BaseHyd_40, QO_PhRDF_BaseHyd_60, QO_PhRDF_BaseHyd_85,
    QO_PhRDF_HBD_HBA_20, QO_PhRDF_HBD_HBA_40, QO_PhRDF_HBD_HBA_60, QO_PhRDF_HBD_HBA_85,
    QO_PhRDF_HBD_Arom_20, QO_PhRDF_HBD_Arom_40, QO_PhRDF_HBD_Arom_60, QO_PhRDF_HBD_Arom_85,
    QO_PhRDF_AromArom_20, QO_PhRDF_AromArom_40, QO_PhRDF_AromArom_60, QO_PhRDF_AromArom_85,
    QO_PhRDF_HBA_Hyd_20, QO_PhRDF_HBA_Hyd_40, QO_PhRDF_HBA_Hyd_60, QO_PhRDF_HBA_Hyd_85,
    QO_PhRDF_BaseHBD_20, QO_PhRDF_BaseHBD_40, QO_PhRDF_BaseHBD_60, QO_PhRDF_BaseHBD_85,
    QO_PhRDF_BaseArom_20, QO_PhRDF_BaseArom_40, QO_PhRDF_BaseArom_60, QO_PhRDF_BaseArom_85,
    QO_PhRDF_HalArom_20, QO_PhRDF_HalArom_40, QO_PhRDF_HalArom_60, QO_PhRDF_HalArom_85,
    QO_PhRDF_HBD_HBD_20, QO_PhRDF_HBD_HBD_40, QO_PhRDF_HBD_HBD_60, QO_PhRDF_HBD_HBD_85,
    QO_PhRDF_HBA_HBA_20, QO_PhRDF_HBA_HBA_40, QO_PhRDF_HBA_HBA_60, QO_PhRDF_HBA_HBA_85,
    QO_PhRDF_BaseHBA_20, QO_PhRDF_BaseHBA_40, QO_PhRDF_BaseHBA_60, QO_PhRDF_BaseHBA_85,
    QO_PhRDF_AcidBase_20, QO_PhRDF_AcidBase_40, QO_PhRDF_AcidBase_60, QO_PhRDF_AcidBase_85,
    QO_PhRDF_AcidHyd_20, QO_PhRDF_AcidHyd_40, QO_PhRDF_AcidHyd_60, QO_PhRDF_AcidHyd_85,
    QO_CosmoRDF_PosNeg_20, QO_CosmoRDF_PosNeg_40, QO_CosmoRDF_PosNeg_65,
    QO_CosmoRDF_NegNeg_20, QO_CosmoRDF_NegNeg_40, QO_CosmoRDF_NegNeg_65,
    QO_CosmoRDF_PosPos_20, QO_CosmoRDF_PosPos_40, QO_CosmoRDF_PosPos_65,

    /* 5. 3-Point Pharmacophore Triangle Spectra TriRDF (21) */
    QO_Tri_BaseHBDArom_Sum, QO_Tri_BaseHBDArom_Compact, QO_Tri_BaseHBDArom_Extended,
    QO_Tri_BaseHBAHyd_Sum, QO_Tri_BaseHBAHyd_Compact, QO_Tri_BaseHBAHyd_Extended,
    QO_Tri_HBDHBAArom_Sum, QO_Tri_HBDHBAArom_Compact, QO_Tri_HBDHBAArom_Extended,
    QO_Tri_HBDHBAHyd_Sum, QO_Tri_HBDHBAHyd_Compact, QO_Tri_HBDHBAHyd_Extended,
    QO_Tri_AromAromBase_Sum, QO_Tri_AromAromBase_Compact, QO_Tri_AromAromBase_Extended,
    QO_Tri_AromAromHBD_Sum, QO_Tri_AromAromHBD_Compact, QO_Tri_AromAromHBD_Extended,
    QO_Tri_HBAHBA_Arom_Sum, QO_Tri_HBAHBA_Arom_Compact, QO_Tri_HBAHBA_Arom_Extended,

    /* 6. 3-Zone Murcko Core / Linker / Terminal Decomposition Zone3 (21) */
    QO_Zone_Ring_Frac, QO_Zone_Ring_LogP, QO_Zone_Ring_HBA, QO_Zone_Ring_HBD,
    QO_Zone_Ring_Base, QO_Zone_Ring_Surf, QO_Zone_Ring_AbsQ,
    QO_Zone_Linker_Frac, QO_Zone_Linker_LogP, QO_Zone_Linker_HBA, QO_Zone_Linker_HBD,
    QO_Zone_Linker_Base, QO_Zone_Linker_Surf, QO_Zone_Linker_AbsQ,
    QO_Zone_Term_Frac, QO_Zone_Term_LogP, QO_Zone_Term_HBA, QO_Zone_Term_HBD,
    QO_Zone_Term_Base, QO_Zone_Term_Surf, QO_Zone_Term_AbsQ,

    /* 7. MDS-2D Shape (11) + Multipoles (5) + USRCAT-2D (32) = 48 */
    QO_MDS2D_Rg, QO_MDS2D_L1, QO_MDS2D_L2, QO_MDS2D_L3,
    QO_MDS2D_Asphericity, QO_MDS2D_NPR1, QO_MDS2D_NPR2,
    QO_MDS2D_BaseAxisPos, QO_MDS2D_BaseCentFrac, QO_MDS2D_HBAxisOffset, QO_MDS2D_AromAxisSpan,
    QO_MDS_LogP_Dipole, QO_MDS_Charge74_Dipole, QO_MDS_Polar_Quad, QO_MDS_LogP_Quad, QO_MDS_BaseAromSpan,
    QO_USRCAT2D_CTD_Mean, QO_USRCAT2D_CTD_Std, QO_USRCAT2D_CTD_Skew,
    QO_USRCAT2D_CST_Mean, QO_USRCAT2D_CST_Std, QO_USRCAT2D_CST_Skew,
    QO_USRCAT2D_FCT_Mean, QO_USRCAT2D_FCT_Std, QO_USRCAT2D_FCT_Skew,
    QO_USRCAT2D_FTF_Mean, QO_USRCAT2D_FTF_Std, QO_USRCAT2D_FTF_Skew,
    QO_USRCAT2D_Hyd_CTD_Mean, QO_USRCAT2D_Hyd_CTD_Std, QO_USRCAT2D_Hyd_FCT_Mean, QO_USRCAT2D_Hyd_FCT_Std,
    QO_USRCAT2D_Arom_CTD_Mean, QO_USRCAT2D_Arom_CTD_Std, QO_USRCAT2D_Arom_FCT_Mean, QO_USRCAT2D_Arom_FCT_Std,
    QO_USRCAT2D_HBD_CTD_Mean, QO_USRCAT2D_HBD_CTD_Std, QO_USRCAT2D_HBD_FCT_Mean, QO_USRCAT2D_HBD_FCT_Std,
    QO_USRCAT2D_HBA_CTD_Mean, QO_USRCAT2D_HBA_CTD_Std, QO_USRCAT2D_HBA_FCT_Mean, QO_USRCAT2D_HBA_FCT_Std,
    QO_USRCAT2D_Base_CTD_Mean, QO_USRCAT2D_Base_CTD_Std, QO_USRCAT2D_Base_FCT_Mean, QO_USRCAT2D_Base_FCT_Std,

    /* 8. Effective-Resistance Pre-Organization (6) + ArRing Contrast (9) = 15 */
    QO_EffRes_Mean, QO_EffRes_Ratio, QO_EffRes_BaseArom, QO_EffRes_HBD_HBA, QO_EffRes_AromArom, QO_RotFrac_Linker,
    QO_ArRing_Count, QO_ArRing_HeteroCount, QO_ArRing_MaxFused,
    QO_ArRing_PhiMin, QO_ArRing_PhiMax, QO_ArRing_PhiSpan, QO_ArRing_QMin, QO_ArRing_QMax, QO_ArRing_PolzMax,

    /* 9. Warhead MicroEnv (10) + Electronic Surface (10) + Alpha-Steric/Peptido/Macro (16) = 36 */
    QO_BaseEnv_LogP, QO_BaseEnv_PhiI, QO_BaseEnv_GBSelf, QO_BaseEnv_RingFrac,
    QO_HBDEnv_LogP, QO_HBDEnv_PhiI, QO_HBDEnv_StericAcc,
    QO_HBAEnv_LogP, QO_HBAEnv_PhiI, QO_HBAEnv_StericAcc,
    QO_C_Surf_Alkyl, QO_C_Surf_AlphaHet, QO_C_Surf_Polar, QO_C_Surf_HyperEWG,
    QO_Hal_Surf_F_Aliph, QO_Hal_Surf_F_Arom, QO_Hal_Surf_ClBrI_Aliph, QO_Hal_Surf_ClBrI_Arom,
    QO_S_Surf_ThioArom, QO_P_Surf_OxoThio,
    QO_Base_AlphaDegMax, QO_Base_AlphaQuat, QO_Base_Vol_d2, QO_Base_Vol_d3, QO_Base_EWG_d2,
    QO_HBD_Vol_d2, QO_HBD_AlphaDegMax, QO_TS_HEA_Score, QO_TS_Statine_Score,
    QO_AmideBond_Count, QO_PeptideLink_Count, QO_Sp3_CH_Branch, QO_Sp3_Quat_Branch, QO_CF_Gem_Count,
    QO_Macrocycle_MaxSize, QO_StericCrowd_Mean,

    /* 10. Field ATS & Cross-Lags (32) + GIN/WL Spectra (24) + PhDist/Chelate (14) = 70 */
    QO_ATS_PhiI_1, QO_ATS_PhiI_2, QO_ATS_PhiI_3, QO_ATS_PhiI_4, QO_ATS_PhiI_5, QO_ATS_PhiI_6,
    QO_ATS_Q74_1, QO_ATS_Q74_2, QO_ATS_Q74_3, QO_ATS_Q74_4, QO_ATS_Q74_5, QO_ATS_Q74_6,
    QO_ATS_StericAcc_1, QO_ATS_StericAcc_2, QO_ATS_StericAcc_3, QO_ATS_StericAcc_4, QO_ATS_StericAcc_5, QO_ATS_StericAcc_6,
    QO_ATS_HB_1, QO_ATS_HB_2, QO_ATS_HB_3, QO_ATS_HB_4, QO_ATS_HB_5, QO_ATS_HB_6,
    QO_CrossLag_CrowdQ74_2, QO_CrossLag_CrowdQ74_3, QO_CrossLag_CrowdQ74_4, QO_CrossLag_CrowdQ74_6,
    QO_CrossLag_LogPHB_2, QO_CrossLag_LogPHB_3, QO_CrossLag_LogPHB_4, QO_CrossLag_LogPHB_6,
    QO_WL2_PhiI_Mean, QO_WL2_PhiI_Max, QO_WL2_PhiI_Min, QO_WL2_PhiI_Std,
    QO_WL2_Q74_Mean, QO_WL2_Q74_Max, QO_WL2_Q74_Min, QO_WL2_Q74_Std,
    QO_WL2_LogP_Mean, QO_WL2_LogP_Max, QO_WL2_LogP_Min, QO_WL2_LogP_Std,
    QO_WL2_HBSign_Mean, QO_WL2_HBSign_Max, QO_WL2_HBSign_Min, QO_WL2_HBSign_Std,
    QO_WL2_Crowd_Mean, QO_WL2_Crowd_Max, QO_WL2_Crowd_Min, QO_WL2_Crowd_Std,
    QO_WL1_HBSign_Max, QO_WL1_HBSign_Min, QO_WL1_Crowd_Max, QO_WL1_Crowd_Std,
    QO_PhDist_BaseArom_Min, QO_PhDist_BaseArom_Max, QO_PhDist_BaseArom_Mean,
    QO_PhDist_BaseHBD_Min, QO_PhDist_BaseHBD_Mean, QO_PhDist_BaseHBA_Min, QO_PhDist_BaseHBA_Mean,
    QO_PhDist_HBDHBA_Min, QO_PhDist_HBDHBA_Max, QO_PhDist_AromArom_Max,
    QO_AcidBase_Chelate, QO_PolarPair_d2, QO_PolarPair_d3, QO_PolarPair_d4,

    /* 11. WL1_ATS (24) + ChemMotif (20) + Chebyshev GFT (18) + SubPair (24) = 86 */
    QO_WL1_ATS_PhiI_d2, QO_WL1_ATS_PhiI_d3, QO_WL1_ATS_PhiI_d4, QO_WL1_ATS_PhiI_d5,
    QO_WL1_ATS_Q74_d2, QO_WL1_ATS_Q74_d3, QO_WL1_ATS_Q74_d4, QO_WL1_ATS_Q74_d5,
    QO_WL1_ATS_LogP_d2, QO_WL1_ATS_LogP_d3, QO_WL1_ATS_LogP_d4, QO_WL1_ATS_LogP_d5,
    QO_WL1_ATS_HB_d2, QO_WL1_ATS_HB_d3, QO_WL1_ATS_HB_d4, QO_WL1_ATS_HB_d5,
    QO_WL1_ATS_Crowd_d2, QO_WL1_ATS_Crowd_d3, QO_WL1_ATS_Crowd_d4, QO_WL1_ATS_Crowd_d5,
    QO_WL1_ATS_Arom_d2, QO_WL1_ATS_Arom_d3, QO_WL1_ATS_Arom_d4, QO_WL1_ATS_Arom_d5,
    QO_Motif_GemPolyO, QO_Motif_GemPolyN, QO_Motif_VicDipCancel, QO_Motif_BetaHetAmine, QO_Motif_PolAlphaBranch,
    QO_Motif_Ring2Ring_d1, QO_Motif_Ring2Ring_d2, QO_Motif_Ring2Ring_d3, QO_Motif_Ring2Ring_d4,
    QO_Motif_RingHetFrac, QO_Motif_RingHetMax, QO_Motif_FusedAtomFrac,
    QO_Motif_AmideArom_d2, QO_Motif_AmideArom_d3, QO_Motif_AmideArom_d4, QO_Motif_AmideArom_d5,
    QO_Motif_AromAliph_d2, QO_Motif_AromAliph_d3, QO_Motif_AromAliph_d4, QO_Motif_Sp3Bridge,
    QO_GFT_Low_PhiI, QO_GFT_Mid_PhiI, QO_GFT_High_PhiI,
    QO_GFT_Low_Q74, QO_GFT_Mid_Q74, QO_GFT_High_Q74,
    QO_GFT_Low_LogP, QO_GFT_Mid_LogP, QO_GFT_High_LogP,
    QO_GFT_Low_HB, QO_GFT_Mid_HB, QO_GFT_High_HB,
    QO_GFT_Low_StericAcc, QO_GFT_Mid_StericAcc, QO_GFT_High_StericAcc,
    QO_GFT_Low_VdWVol, QO_GFT_Mid_VdWVol, QO_GFT_High_VdWVol,
    QO_SubPair_T0T0_d3, QO_SubPair_T0T1_d3, QO_SubPair_T1T1_d4, QO_SubPair_T1T1_d6,
    QO_SubPair_T0T3_d2, QO_SubPair_T0T3_d3, QO_SubPair_T1T3_d3, QO_SubPair_T1T3_d5,
    QO_SubPair_T3T6_d3, QO_SubPair_T4T5_d3, QO_SubPair_T4T5_d4, QO_SubPair_T4T1_d3,
    QO_SubPair_T5T1_d3, QO_SubPair_T6T6_d3, QO_SubPair_T5T6_d2, QO_SubPair_T5T6_d3,
    QO_SubPair_T7T1_d2, QO_SubPair_T7T3_d3, QO_SubPair_T7T5_d3, QO_SubPair_T7T6_d3,
    QO_SubPair_T2T1_d2, QO_SubPair_T2T3_d3, QO_SubPair_T2T4_d3, QO_SubPair_T0T5_d3,

    /* 12. TopoTorsion (32) + AngleTriplets (16) + Norm Vol/Crowd Shells (14) = 62 */
    QO_TopoTorsion_00, QO_TopoTorsion_01, QO_TopoTorsion_02, QO_TopoTorsion_03,
    QO_TopoTorsion_04, QO_TopoTorsion_05, QO_TopoTorsion_06, QO_TopoTorsion_07,
    QO_TopoTorsion_08, QO_TopoTorsion_09, QO_TopoTorsion_10, QO_TopoTorsion_11,
    QO_TopoTorsion_12, QO_TopoTorsion_13, QO_TopoTorsion_14, QO_TopoTorsion_15,
    QO_TopoTorsion_16, QO_TopoTorsion_17, QO_TopoTorsion_18, QO_TopoTorsion_19,
    QO_TopoTorsion_20, QO_TopoTorsion_21, QO_TopoTorsion_22, QO_TopoTorsion_23,
    QO_TopoTorsion_24, QO_TopoTorsion_25, QO_TopoTorsion_26, QO_TopoTorsion_27,
    QO_TopoTorsion_28, QO_TopoTorsion_29, QO_TopoTorsion_30, QO_TopoTorsion_31,
    QO_Triplet_CyclicAmidine, QO_Triplet_AcycAmidine, QO_Triplet_BaseAlphaBr, QO_Triplet_BaseAlphaQuat,
    QO_Triplet_HEA_Bridge, QO_Triplet_Statine_Bridge, QO_Triplet_Sulfonamide, QO_Triplet_SecAmide,
    QO_Triplet_TertAmide, QO_Triplet_UreaCarbamate, QO_Triplet_ArylF_CF3, QO_Triplet_ArOrthoSub,
    QO_Triplet_ArMetaSub, QO_Triplet_ArParaSub, QO_Triplet_AliphRingN, QO_Triplet_HeteroArRing,
    QO_VolShell_Norm_d2, QO_VolShell_Norm_d3, QO_VolShell_Norm_d4, QO_VolShell_Norm_d5,
    QO_VolShell_Norm_d6, QO_VolShell_Norm_d7, QO_VolShell_Norm_d8,
    QO_CrowdShell_Norm_d2, QO_CrowdShell_Norm_d3, QO_CrowdShell_Norm_d4, QO_CrowdShell_Norm_d5,
    QO_CrowdShell_Norm_d6, QO_CrowdShell_Norm_d7, QO_CrowdShell_Norm_d8,

    NUM_QSAR_ORIG_DESCRIPTORS
};

_Static_assert(NUM_QSAR_ORIG_DESCRIPTORS == 551, "Expected exactly 551 QSAR original descriptors");

/* ============================================================================
 * Precomputed Kernel & Lookup Tables (Initialized Once Per Thread)
 * ============================================================================ */

typedef struct {
    double k_ph[QORIG_PH_MAX_D + 1][4];
    double k_cr[QORIG_CR_MAX_D + 1][3];
    int8_t torsion_lut[4096]; /* 8^4 -> 0..31 or -1 */
    bool initialized;
} qorig_tables_t;

static _Thread_local qorig_tables_t g_qo_tbl;

static const uint8_t k_torsion_patterns[32][4] = {
    {0,0,0,0}, {1,1,1,1}, {1,1,1,7}, {1,1,0,0},
    {1,0,0,1}, {1,1,2,5}, {1,1,2,4}, {1,2,4,0},
    {1,2,4,1}, {1,1,4,2}, {5,2,4,0}, {5,2,4,1},
    {0,2,4,0}, {4,0,2,5}, {4,0,2,4}, {6,0,0,3},
    {6,0,0,4}, {6,0,0,6}, {6,0,0,2}, {3,0,0,1},
    {3,0,0,0}, {3,0,0,3}, {1,1,6,0}, {1,0,6,0},
    {0,6,0,0}, {6,2,0,0}, {5,2,6,0}, {4,2,4,0},
    {1,1,4,1}, {4,1,1,4}, {7,0,0,3}, {7,0,0,6},
};

static const uint8_t k_sub_pairs[24][3] = {
    {0,0,3}, {0,1,3}, {1,1,4}, {1,1,6},
    {0,3,2}, {0,3,3}, {1,3,3}, {1,3,5},
    {3,6,3}, {4,5,3}, {4,5,4}, {4,1,3},
    {5,1,3}, {6,6,3}, {5,6,2}, {5,6,3},
    {7,1,2}, {7,3,3}, {7,5,3}, {7,6,3},
    {2,1,2}, {2,3,3}, {2,4,3}, {0,5,3},
};

static void qorig_ensure_tables(void) {
    if (g_qo_tbl.initialized) return;
    static const double r_ph[4] = {2.0, 4.0, 6.0, 8.5};
    static const double r_cr[3] = {2.0, 4.0, 6.5};
    memset(&g_qo_tbl, 0, sizeof(g_qo_tbl));
    for (int d = 1; d <= QORIG_PH_MAX_D; d++) {
        for (int k = 0; k < 4; k++) {
            double diff = (double)d - r_ph[k];
            g_qo_tbl.k_ph[d][k] = exp(-0.55 * diff * diff);
        }
    }
    for (int d = 1; d <= QORIG_CR_MAX_D; d++) {
        for (int k = 0; k < 3; k++) {
            double diff = (double)d - r_cr[k];
            g_qo_tbl.k_cr[d][k] = exp(-0.60 * diff * diff);
        }
    }
    memset(g_qo_tbl.torsion_lut, -1, sizeof(g_qo_tbl.torsion_lut));
    for (int i = 0; i < 32; i++) {
        int a = k_torsion_patterns[i][0], b = k_torsion_patterns[i][1];
        int c = k_torsion_patterns[i][2], d = k_torsion_patterns[i][3];
        g_qo_tbl.torsion_lut[(a << 9) | (b << 6) | (c << 3) | d] = (int8_t)i;
        g_qo_tbl.torsion_lut[(d << 9) | (c << 6) | (b << 3) | a] = (int8_t)i;
    }
    g_qo_tbl.initialized = true;
}

/* ============================================================================
 * Physical Element Constants & Helpers
 * ============================================================================ */

static inline double qo_sigma_i(int z) {
    switch (z) {
        case 6:  return  0.00;
        case 7:  return  0.30;
        case 8:  return  0.38;
        case 9:  return  0.54;
        case 15: return  0.12;
        case 16: return  0.25;
        case 17: return  0.47;
        case 35: return  0.45;
        case 53: return  0.40;
        case 5:  return -0.10;
        case 14: return -0.12;
        default: return  0.15;
    }
}

static inline double qo_vdw_r(int z) {
    switch (z) {
        case 1:  return 1.20;
        case 5:  return 1.92;
        case 6:  return 1.70;
        case 7:  return 1.55;
        case 8:  return 1.52;
        case 9:  return 1.47;
        case 14: return 2.10;
        case 15: return 1.80;
        case 16: return 1.80;
        case 17: return 1.75;
        case 35: return 1.85;
        case 53: return 1.98;
        default: return 1.80;
    }
}

static inline double qo_polz(int z) {
    switch (z) {
        case 1:  return 0.667;
        case 5:  return 3.03;
        case 6:  return 1.76;
        case 7:  return 1.10;
        case 8:  return 0.802;
        case 9:  return 0.557;
        case 14: return 5.38;
        case 15: return 3.63;
        case 16: return 2.90;
        case 17: return 2.18;
        case 35: return 3.05;
        case 53: return 5.35;
        default: return 2.00;
    }
}

static inline double qo_mcgowan_v(int z) {
    switch (z) {
        case 1:  return  8.71;
        case 5:  return 18.32;
        case 6:  return 16.35;
        case 7:  return 14.39;
        case 8:  return 12.43;
        case 9:  return 10.48;
        case 14: return 26.83;
        case 15: return 24.87;
        case 16: return 22.91;
        case 17: return 20.95;
        case 35: return 26.21;
        case 53: return 34.53;
        default: return 20.00;
    }
}

static inline double qo_bond_len(int z1, int z2, double bo) {
    double r1 = qo_vdw_r(z1) * 0.45;
    double r2 = qo_vdw_r(z2) * 0.45;
    double shift = (bo == 1.5) ? 0.08 : (bo == 2.0 ? 0.16 : (bo == 3.0 ? 0.26 : 0.0));
    double len = r1 + r2 - shift;
    return len > 1.05 ? len : 1.05;
}

static inline double qo_clamp(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline double qo_pow10_clamped(double x, double lo, double hi) {
    double c = qo_clamp(x, lo, hi);
    return pow(10.0, c);
}

/* ============================================================================
 * Small Statistical Helpers
 * ============================================================================ */

static void qo_moments3(const double* vals, int n, double out[3]) {
    if (n <= 0) { out[0] = out[1] = out[2] = 0.0; return; }
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += vals[i];
    double mean = sum / (double)n;
    double m2 = 0.0, m3 = 0.0;
    for (int i = 0; i < n; i++) {
        double df = vals[i] - mean;
        double d2 = df * df;
        m2 += d2;
        m3 += d2 * df;
    }
    double var = m2 / (double)n;
    double sk3 = m3 / (double)n;
    out[0] = mean;
    out[1] = var > 0.0 ? sqrt(var) : 0.0;
    out[2] = copysign(cbrt(fabs(sk3)), sk3);
}

static void qo_moments2_w(const double* vals, const double* w, int n, double out[2]) {
    double wsum = 0.0, wv = 0.0;
    for (int i = 0; i < n; i++) {
        wsum += w[i];
        wv += w[i] * vals[i];
    }
    if (wsum <= 1e-9) { out[0] = out[1] = 0.0; return; }
    double mean = wv / wsum;
    double wv2 = 0.0;
    for (int i = 0; i < n; i++) {
        double df = vals[i] - mean;
        wv2 += w[i] * df * df;
    }
    double var = wv2 / wsum;
    out[0] = mean;
    out[1] = var > 0.0 ? sqrt(var) : 0.0;
}

static void qo_tri_stats(const int* ia, const double* wa, int na,
                         const int* ib, const double* wb, int nb,
                         const int* ic, const double* wc, int nc,
                         const int16_t* dist, int n, bool same_ab,
                         double out[3]) {
    if (na == 0 || nb == 0 || nc == 0) { out[0] = out[1] = out[2] = 0.0; return; }
    double s_tot = 0.0, s_comp = 0.0, s_ext = 0.0;
    for (int a = 0; a < na; a++) {
        int u = ia[a];
        double wu = wa[a];
        const int16_t* du = dist + (size_t)u * (size_t)n;
        int b0 = same_ab ? (a + 1) : 0;
        for (int b = b0; b < nb; b++) {
            int v = ib[b];
            if (v == u) continue;
            int duv = du[v];
            if (duv <= 0) continue;
            double wuv = wu * wb[b];
            const int16_t* dv = dist + (size_t)v * (size_t)n;
            for (int c = 0; c < nc; c++) {
                int t = ic[c];
                if (t == u || t == v) continue;
                int dut = du[t], dvt = dv[t];
                if (dut <= 0 || dvt <= 0) continue;
                double perim = (double)(duv + dut + dvt);
                double wt = wuv * wc[c];
                double dc = perim - 9.0;
                double de = perim - 17.0;
                s_tot  += wt;
                s_comp += wt * exp(-0.07 * dc * dc);
                s_ext  += wt * exp(-0.035 * de * de);
            }
        }
    }
    out[0] = log1p(s_tot);
    out[1] = log1p(s_comp);
    out[2] = log1p(s_ext);
}

static void qo_pair_minmaxmean(const int* ia, int na, const int* ib, int nb,
                               const int16_t* dist, int n, bool same,
                               double* out_min, double* out_max, double* out_mean) {
    double mn = 1e9, mx = 0.0, sum = 0.0;
    int cnt = 0;
    for (int a = 0; a < na; a++) {
        int u = ia[a];
        const int16_t* du = dist + (size_t)u * (size_t)n;
        int b0 = same ? (a + 1) : 0;
        for (int b = b0; b < nb; b++) {
            int v = ib[b];
            if (u == v) continue;
            int d = du[v];
            if (d > 0) {
                double dd = (double)d;
                if (dd < mn) mn = dd;
                if (dd > mx) mx = dd;
                sum += dd;
                cnt++;
            }
        }
    }
    if (cnt == 0) {
        if (out_min) *out_min = 0.0;
        if (out_max) *out_max = 0.0;
        if (out_mean) *out_mean = 0.0;
    } else {
        if (out_min) *out_min = mn;
        if (out_max) *out_max = mx;
        if (out_mean) *out_mean = sum / (double)cnt;
    }
}

/* ============================================================================
 * Main Single-Pass Engine (551 Descriptors)
 * ============================================================================ */

static int compute_qsar_orig_all(const molecule_t* mol, descriptor_value_t* values) {
    for (int k = 0; k < NUM_QSAR_ORIG_DESCRIPTORS; k++) values[k].d = 0.0;
    if (!mol || mol->num_atoms <= 0) return NUM_QSAR_ORIG_DESCRIPTORS;

    qorig_ensure_tables();

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n <= 0) return NUM_QSAR_ORIG_DESCRIPTORS;
    if (!fast_graph_ensure_bfs(g)) return NUM_QSAR_ORIG_DESCRIPTORS;

    const int n = g->n;
    const int16_t* dist = g->dist;
    const double* q_all = gasteiger_charges(mol);
    const double* q_imph = gasteiger_h_charges(mol);

    /* Contiguous per-atom double workspace: 26 arrays of length n */
    enum { N_DBL_ARRS = 26 };
    double stack_dbl[N_DBL_ARRS * QORIG_STACK_ATOMS];
    double* dbuf = (n <= QORIG_STACK_ATOMS)
        ? stack_dbl
        : (double*)malloc((size_t)N_DBL_ARRS * (size_t)n * sizeof(double));
    if (!dbuf) return NUM_QSAR_ORIG_DESCRIPTORS;

    /* Contiguous per-atom int/flag workspace: 14 int arrays + 18 uint8 arrays */
    enum { N_INT_ARRS = 14, N_U8_ARRS = 18 };
    int stack_int[N_INT_ARRS * QORIG_STACK_ATOMS];
    uint8_t stack_u8[N_U8_ARRS * QORIG_STACK_ATOMS];
    int* ibuf = (n <= QORIG_STACK_ATOMS)
        ? stack_int
        : (int*)malloc((size_t)N_INT_ARRS * (size_t)n * sizeof(int));
    uint8_t* ubuf = (n <= QORIG_STACK_ATOMS)
        ? stack_u8
        : (uint8_t*)malloc((size_t)N_U8_ARRS * (size_t)n * sizeof(uint8_t));
    if (!ibuf || !ubuf) {
        if (dbuf != stack_dbl) free(dbuf);
        if (ibuf && ibuf != stack_int) free(ibuf);
        if (ubuf && ubuf != stack_u8) free(ubuf);
        return NUM_QSAR_ORIG_DESCRIPTORS;
    }
    memset(ubuf, 0, (size_t)N_U8_ARRS * (size_t)n);

    /* Slice double arrays */
    double* q_sig       = dbuf +  0 * n;
    double* q_h_avg     = dbuf +  1 * n;
    double* logp_a      = dbuf +  2 * n;
    double* mr_a        = dbuf +  3 * n;
    double* sig_atom    = dbuf +  4 * n;
    double* phi_I       = dbuf +  5 * n;
    double* q_pi        = dbuf +  6 * n;
    double* q_h_pi      = dbuf +  7 * n;
    double* q_tot       = dbuf +  8 * n;
    double* q_h_tot     = dbuf +  9 * n;
    double* steric_acc  = dbuf + 10 * n;
    double* crowd       = dbuf + 11 * n;
    double* r_vdw       = dbuf + 12 * n;
    double* vdw_vol     = dbuf + 13 * n;
    double* polz        = dbuf + 14 * n;
    double* r_born      = dbuf + 15 * n;
    double* a_heavy     = dbuf + 16 * n;
    double* a_h_tot     = dbuf + 17 * n;
    double* hba_eff     = dbuf + 18 * n;
    double* hbd_eff     = dbuf + 19 * n;
    double* q74         = dbuf + 20 * n;
    double* r_base      = dbuf + 21 * n;
    double* r_acid      = dbuf + 22 * n;
    double* sig_pos_a   = dbuf + 23 * n;
    double* sig_neg_a   = dbuf + 24 * n;
    double* hb_tot      = dbuf + 25 * n;

    /* Slice int arrays */
    int* Z           = ibuf +  0 * n;
    int* fc          = ibuf +  1 * n;
    int* nh          = ibuf +  2 * n;
    int* deg         = ibuf +  3 * n;
    int* n2_arr      = ibuf +  4 * n;
    int* n3_arr      = ibuf +  5 * n;
    int* acid_sites  = ibuf +  6 * n;
    int* base_sites  = ibuf +  7 * n;
    int* ring_sys_id = ibuf +  8 * n;
    int* atype       = ibuf +  9 * n;
    int* tcls        = ibuf + 10 * n;
    int* rem_deg     = ibuf + 11 * n;
    int* q_bfs       = ibuf + 12 * n;
    int* idx_tmp     = ibuf + 13 * n;

    /* Slice uint8 flags */
    uint8_t* arom           = ubuf +  0 * n;
    uint8_t* in_ring        = ubuf +  1 * n;
    uint8_t* is_carbonyl_c  = ubuf +  2 * n;
    uint8_t* is_carboxyl_c  = ubuf +  3 * n;
    uint8_t* is_urea_lac_c  = ubuf +  4 * n;
    uint8_t* is_amidine_c   = ubuf +  5 * n;
    uint8_t* is_sulfonyl_s  = ubuf +  6 * n;
    uint8_t* is_sulfoxide_s = ubuf +  7 * n;
    uint8_t* is_phosph_p    = ubuf +  8 * n;
    uint8_t* is_nitro_n     = ubuf +  9 * n;
    uint8_t* is_nitrile_n   = ubuf + 10 * n;
    uint8_t* is_amide_n     = ubuf + 11 * n;
    uint8_t* is_arom_lac_n  = ubuf + 12 * n;
    uint8_t* is_imide_n     = ubuf + 13 * n;
    uint8_t* is_ester_o     = ubuf + 14 * n;
    uint8_t* is_sp2_c       = ubuf + 15 * n;
    uint8_t* is_quinone_c   = ubuf + 16 * n;
    uint8_t* peeled         = ubuf + 17 * n;

    /* ---- 1. Extract heavy-atom properties, Gasteiger (heavy+H), Crippen LogP/MR ---- */
    double wclogp_tot = 0.0, mr_tot = 0.0;
    int tot_h = 0;
    for (int i = 0; i < n; i++) {
        int orig = g->h2a[i];
        const atom_t* a = &mol->atoms[orig];
        Z[i] = (int)a->element;
        fc[i] = a->charge;
        arom[i] = a->aromatic ? 1 : 0;
        in_ring[i] = atom_in_ring(a) ? 1 : 0;
        deg[i] = g->deg[i];

        /* Exact attached H count and average H charge (implicit + explicit H invariant!) */
        int imp_h = a->implicit_h_count;
        int exp_h = 0;
        double qh_sum = 0.0;
        if (q_imph && imp_h > 0) qh_sum += (double)imp_h * q_imph[orig];
        for (int k = 0; k < a->num_neighbors; k++) {
            int nb = a->neighbors[k];
            if (mol->atoms[nb].element == ELEM_H) {
                exp_h++;
                if (q_all) qh_sum += q_all[nb];
            }
        }
        nh[i] = imp_h + exp_h;
        tot_h += nh[i];
        double qs = q_all ? q_all[orig] : 0.0;
        q_sig[i] = isfinite(qs) ? qs : 0.0;
        q_h_avg[i] = (nh[i] > 0 && isfinite(qh_sum)) ? (qh_sum / (double)nh[i]) : 0.0;

        /* Wildman-Crippen per-heavy-atom LogP & MR (including attached H's!) */
        wc_contribution_t wc = wc_contributions[wc_atom_type(mol, a)];
        if (nh[i] > 0) {
            wc_contribution_t wch = wc_contributions[wc_hydrogen_type(mol, a)];
            wc.logp += (double)nh[i] * wch.logp;
            wc.mr   += (double)nh[i] * wch.mr;
        }
        logp_a[i] = wc.logp;
        mr_a[i]   = wc.mr;
        wclogp_tot += wc.logp;
        mr_tot     += wc.mr;
    }

    /* ---- 2. Functional-group perception (includes aromatic lactam/imide, P=O, S=O) ---- */
    for (int i = 0; i < n; i++) {
        int s = g->adj_off[i], e = g->adj_off[i + 1];
        if (Z[i] == 6) {
            bool has_do = false, has_ge15 = false;
            int oh_or_om = 0, n_nb_n = 0;
            bool has_dn_ge15 = false;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                double bo = g->adj_bo[p];
                if (bo >= 1.5) has_ge15 = true;
                if (Z[v] == 8 && bo == 2.0) has_do = true;
                if (Z[v] == 8 && bo == 1.0 && deg[v] == 1 && (nh[v] >= 1 || fc[v] == -1)) oh_or_om++;
                if (Z[v] == 7) {
                    n_nb_n++;
                    if (bo >= 1.5) has_dn_ge15 = true;
                }
            }
            if (has_do) {
                is_carbonyl_c[i] = 1;
                if (oh_or_om >= 1) is_carboxyl_c[i] = 1;
                if (n_nb_n >= 2 || (n_nb_n >= 1 && in_ring[i])) is_urea_lac_c[i] = 1;
            } else if (n_nb_n >= 2 && has_dn_ge15) {
                is_amidine_c[i] = 1;
            }
            if (arom[i] || has_ge15) is_sp2_c[i] = 1;
        } else if (Z[i] == 16) {
            int oc = 0;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                double bo = g->adj_bo[p];
                if (Z[v] == 8 && deg[v] == 1 && (bo == 2.0 || (bo == 1.0 && fc[v] == -1))) oc++;
            }
            if (oc >= 2) is_sulfonyl_s[i] = 1;
            else if (oc == 1 && !arom[i]) is_sulfoxide_s[i] = 1;
        } else if (Z[i] == 15) {
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                double bo = g->adj_bo[p];
                if (Z[v] == 8 && deg[v] == 1 && (bo == 2.0 || fc[v] == -1)) {
                    is_phosph_p[i] = 1;
                    break;
                }
            }
        } else if (Z[i] == 7) {
            int oc = 0;
            bool has_triple = false;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                double bo = g->adj_bo[p];
                if (Z[v] == 8 && deg[v] == 1 && (bo == 2.0 || fc[v] == -1)) oc++;
                if (bo == 3.0) has_triple = true;
            }
            if (oc >= 2) is_nitro_n[i] = 1;
            else if (deg[i] == 1 && has_triple) is_nitrile_n[i] = 1;
        }
    }

    for (int i = 0; i < n; i++) {
        int s = g->adj_off[i], e = g->adj_off[i + 1];
        if (Z[i] == 7) {
            int n_carb = 0, n_sulf = 0;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (is_carbonyl_c[v]) n_carb++;
                if (is_sulfonyl_s[v]) n_sulf++;
            }
            if (n_carb >= 1 || (!arom[i] && n_sulf >= 1)) is_amide_n[i] = 1;
            if (n_carb >= 1 && in_ring[i] && arom[i]) is_arom_lac_n[i] = 1;
            if (n_carb >= 2) is_imide_n[i] = 1;
        } else if (Z[i] == 8 && deg[i] == 2) {
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (is_carbonyl_c[v] || is_sulfonyl_s[v] || is_phosph_p[v]) {
                    is_ester_o[i] = 1;
                    break;
                }
            }
        }
    }

    /* Quinone / conjugated ring dione detection */
    {
        int n_rco = 0;
        for (int i = 0; i < n; i++) {
            if (is_carbonyl_c[i] && in_ring[i]) idx_tmp[n_rco++] = i;
        }
        for (int a = 0; a < n_rco; a++) {
            int u = idx_tmp[a];
            for (int b = a + 1; b < n_rco; b++) {
                int v = idx_tmp[b];
                int d = dist[(size_t)u * (size_t)n + (size_t)v];
                if (d == 2 || d == 3) {
                    is_quinone_c[u] = 1;
                    is_quinone_c[v] = 1;
                }
            }
        }
    }

    /* ---- 3. Taft Inductive Field Phi_I & Shell Counts n2, n3 (NEON-friendly) ---- */
    for (int i = 0; i < n; i++) {
        double si = qo_sigma_i(Z[i]);
        if (fc[i] > 0) si += 0.65 * (double)fc[i];
        if (fc[i] < 0) si -= 0.55 * (double)(-fc[i]);
        if (is_carbonyl_c[i]) si += 0.35;
        if (is_sulfonyl_s[i]) si += 0.60;
        if (is_phosph_p[i])   si += 0.45;
        if (is_nitro_n[i])    si += 0.65;
        if (Z[i] == 6) {
            int nf = 0;
            bool has_tr = false;
            for (int p = g->adj_off[i]; p < g->adj_off[i + 1]; p++) {
                if (Z[g->adj_to[p]] == 9) nf++;
                if (g->adj_bo[p] == 3.0) has_tr = true;
            }
            if (nf >= 2) si += 0.15 * (double)nf;
            if (has_tr)  si += 0.45;
        }
        sig_atom[i] = si;
    }

    static const double k_decay[6] = {0.0, 1.0, 0.45, 0.2025, 0.091125, 0.041006};
    for (int i = 0; i < n; i++) {
        const int16_t* di = dist + (size_t)i * (size_t)n;
        double acc = 0.0;
        int c2 = 0, c3 = 0;
        for (int j = 0; j < n; j++) {
            int d = di[j];
            if ((unsigned)(d - 1) < 5u) {
                acc += k_decay[d] * sig_atom[j];
                if (d == 2) c2++;
                else if (d == 3) c3++;
            }
        }
        phi_I[i] = acc;
        n2_arr[i] = c2;
        n3_arr[i] = c3;
    }

    /* ---- 4. Pi-Mesomeric Charge Transfer (incl. aromatic lactam/imide, P=O, S=O) ---- */
    memset(q_pi, 0, (size_t)n * sizeof(double));
    memset(q_h_pi, 0, (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        int s = g->adj_off[i], e = g->adj_off[i + 1];
        if (Z[i] == 7 && !is_nitro_n[i]) {
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (is_carbonyl_c[v]) {
                    for (int q = g->adj_off[v]; q < g->adj_off[v + 1]; q++) {
                        int w = g->adj_to[q];
                        if (Z[w] == 8 && g->adj_bo[q] == 2.0) {
                            double wt = is_arom_lac_n[i] ? 0.32 : (is_urea_lac_c[v] ? 0.26 : 0.20);
                            q_pi[i] += wt * 0.5;
                            if (nh[i] > 0) q_h_pi[i] += (wt * 0.5) / (double)nh[i];
                            else q_pi[i] += wt * 0.5;
                            q_pi[w] -= wt;
                        }
                    }
                } else if (is_sulfonyl_s[v]) {
                    for (int q = g->adj_off[v]; q < g->adj_off[v + 1]; q++) {
                        int w = g->adj_to[q];
                        if (Z[w] == 8 && deg[w] == 1) {
                            q_pi[i] += 0.08;
                            q_pi[w] -= 0.08;
                            if (nh[i] > 0) q_h_pi[i] += 0.05 / (double)nh[i];
                        }
                    }
                }
            }
        } else if (Z[i] == 8 && deg[i] <= 2 && !arom[i]) {
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (g->adj_bo[p] == 1.0 && is_carbonyl_c[v]) {
                    for (int q = g->adj_off[v]; q < g->adj_off[v + 1]; q++) {
                        int w = g->adj_to[q];
                        if (w != i && Z[w] == 8 && g->adj_bo[q] == 2.0) {
                            double wt = (nh[i] > 0) ? 0.14 : 0.09;
                            q_pi[i] += wt * 0.5;
                            if (nh[i] > 0) q_h_pi[i] += (wt * 0.5) / (double)nh[i];
                            else q_pi[i] += wt * 0.5;
                            q_pi[w] -= wt;
                        }
                    }
                }
            }
        } else if (is_sulfoxide_s[i] && fc[i] == 0) {
            for (int p = s; p < e; p++) {
                int w = g->adj_to[p];
                if (Z[w] == 8 && deg[w] == 1) {
                    q_pi[i] += 0.30;
                    q_pi[w] -= 0.30;
                }
            }
        } else if (is_phosph_p[i]) {
            for (int p = s; p < e; p++) {
                int w = g->adj_to[p];
                if (Z[w] == 8 && deg[w] == 1 && g->adj_bo[p] == 2.0) {
                    q_pi[i] += 0.35;
                    q_pi[w] -= 0.35;
                }
            }
        }
        /* Push-pull aromatic aniline/phenol to ortho/para EWG */
        if ((Z[i] == 7 || Z[i] == 8) && !arom[i] && !is_nitro_n[i] && !is_amide_n[i]) {
            bool has_ar = false;
            for (int p = s; p < e; p++) if (arom[g->adj_to[p]]) { has_ar = true; break; }
            if (has_ar) {
                const int16_t* di = dist + (size_t)i * (size_t)n;
                for (int j = 0; j < n; j++) {
                    if (j == i) continue;
                    int d = di[j];
                    if ((d == 3 || d == 5) && (is_nitro_n[j] || is_carbonyl_c[j] || is_sulfonyl_s[j])) {
                        double wt = (d == 5) ? 0.12 : 0.08;
                        q_pi[i] += wt;
                        q_pi[j] -= wt * 0.5;
                        if (nh[i] > 0) q_h_pi[i] += 0.04 / (double)nh[i];
                        for (int q = g->adj_off[j]; q < g->adj_off[j + 1]; q++) {
                            int w = g->adj_to[q];
                            if (Z[w] == 8 && deg[w] == 1) q_pi[w] -= wt * 0.25;
                        }
                    }
                }
            }
        }
    }

    double qpi_abs_sum = 0.0, qpi_abs_max = 0.0, polz_sum = 0.0, crowd_sum = 0.0;
    for (int i = 0; i < n; i++) {
        q_tot[i] = q_sig[i] + q_pi[i];
        q_h_tot[i] = q_h_avg[i] + q_h_pi[i];
        double aq = fabs(q_pi[i]);
        qpi_abs_sum += aq;
        if (aq > qpi_abs_max) qpi_abs_max = aq;

        steric_acc[i] = 1.0 / (1.0 + 0.16 * (double)n2_arr[i] + 0.06 * (double)n3_arr[i]);
        crowd[i] = 1.0 - steric_acc[i];
        crowd_sum += crowd[i];
        r_vdw[i] = qo_vdw_r(Z[i]);
        vdw_vol[i] = (4.0 / 3.0) * M_PI * r_vdw[i] * r_vdw[i] * r_vdw[i];
        polz[i] = qo_polz(Z[i]);
        polz_sum += polz[i];
        r_born[i] = r_vdw[i] * (1.0 + 0.14 * (double)deg[i] + 0.07 * (double)n2_arr[i] + 0.025 * (double)n3_arr[i]);

        double ef = 1.0 - 0.20 * (double)deg[i] - 0.11 * (double)nh[i];
        if (ef < 0.08) ef = 0.08;
        a_heavy[i] = 4.0 * M_PI * r_vdw[i] * r_vdw[i] * ef * (0.55 + 0.45 * steric_acc[i]);
        a_h_tot[i] = 7.2 * (0.50 + 0.50 * steric_acc[i]) * (double)nh[i];
    }

    /* ---- 5. COSMO-2D (Neutral) + HBA_eff/HBD_eff + AFPSA + ChemSurf32 + Electronic Surface ---- */
    static const double k_sig_c[7] = {-3.0, -1.8, -0.8, 0.0, 0.8, 1.8, 3.0};
    double cosmo_prof[7] = {0};
    double cosmo_mpos = 0.0, cosmo_mneg = 0.0, cosmo_hbd = 0.0, cosmo_hba = 0.0, cosmo_area = 0.0;
    double afpsa[12] = {0};
    double csurf[32] = {0};
    double c_alkyl = 0.0, c_alpha = 0.0, c_polar = 0.0, c_ewg = 0.0;
    double f_aliph = 0.0, f_arom = 0.0, hal_aliph = 0.0, hal_arom = 0.0, s_thio = 0.0, p_oxth = 0.0;
    double arom_lac_pol = 0.0, imide_pol = 0.0, quinone_pol = 0.0;
    double lser_a_polch = 0.0, lser_b_phosph = 0.0;
    double cav_disp = 0.0, cav_area_tot = 0.0, cav_area_pol = 0.0, exposed_logp = 0.0, pi_polz = 0.0;
    int arom_lac_cnt = 0;

    for (int i = 0; i < n; i++) {
        sig_pos_a[i] = 0.0;
        sig_neg_a[i] = 0.0;
        hba_eff[i] = 0.0;
        hbd_eff[i] = 0.0;

        /* Neutral COSMO-2D heavy + H */
        double ah = a_heavy[i];
        double denom_a = ah > 6.0 ? ah : 6.0;
        double si = 100.0 * q_tot[i] / denom_a;
        if (si < -0.5 && phi_I[i] > 0.35 && Z[i] == 8 && deg[i] == 2) {
            si *= exp(-0.5 * (phi_I[i] - 0.35));
        }
        double sic = qo_clamp(si, -4.5, 4.5);
        for (int b = 0; b < 7; b++) {
            double df = sic - k_sig_c[b];
            cosmo_prof[b] += ah * exp(-1.2 * df * df);
        }
        cosmo_area += ah;
        if (sic >= 0.0) {
            cosmo_mpos += ah * sic * sic;
            if (sic > 0.95) {
                double ex = ah * (sic - 0.95);
                cosmo_hbd += ex;
                sig_pos_a[i] += ex * 0.05;
            }
        } else {
            cosmo_mneg += ah * sic * sic;
            if (-sic > 0.95) {
                double ex = ah * (-sic - 0.95);
                cosmo_hba += ex;
                sig_neg_a[i] += ex * 0.05;
            }
        }
        if (nh[i] > 0) {
            double aht = a_h_tot[i];
            double sh = qo_clamp(100.0 * q_h_tot[i] / 7.2, -4.5, 4.5);
            for (int b = 0; b < 7; b++) {
                double df = sh - k_sig_c[b];
                cosmo_prof[b] += aht * exp(-1.2 * df * df);
            }
            cosmo_area += aht;
            if (sh >= 0.0) {
                cosmo_mpos += aht * sh * sh;
                if (sh > 0.95) {
                    double ex = aht * (sh - 0.95);
                    cosmo_hbd += ex;
                    sig_pos_a[i] += ex * 0.05;
                }
            } else {
                cosmo_mneg += aht * sh * sh;
            }
        }

        /* HBA_eff / HBD_eff + AFPSA */
        int s = g->adj_off[i], e = g->adj_off[i + 1];
        double ind_damp = exp(-0.55 * (phi_I[i] > 0.15 ? phi_I[i] - 0.15 : 0.0));
        double ind_boost = exp(0.30 * qo_clamp(phi_I[i], -0.5, 2.0));
        double acc_f = 0.4 + 0.6 * steric_acc[i];
        double area_px = r_vdw[i] * r_vdw[i] * acc_f;

        bool has_arom_nb = false, has_do = false, has_tr = false, has_het_nb = false;
        for (int p = s; p < e; p++) {
            int v = g->adj_to[p];
            if (arom[v]) has_arom_nb = true;
            if (g->adj_bo[p] == 2.0) has_do = true;
            if (g->adj_bo[p] == 3.0) has_tr = true;
            if (Z[v] != 6 && Z[v] != 1) has_het_nb = true;
        }

        double b0 = 0.0;
        if (Z[i] == 8) {
            if (deg[i] == 1 && fc[i] == -1) {
                b0 = 3.2;
                afpsa[1] += area_px * 2.0;
            } else if (deg[i] == 1 && has_do && s < e) {
                int nb = g->adj_to[s];
                if (is_phosph_p[nb]) {
                    b0 = 3.0;
                    lser_b_phosph += b0 * ind_damp * acc_f;
                    afpsa[8] += area_px * 2.0 * ind_damp;
                } else if (is_sulfoxide_s[nb]) {
                    b0 = 2.6;
                    lser_b_phosph += 0.8 * b0 * ind_damp * acc_f;
                    afpsa[8] += area_px * 2.0 * ind_damp;
                } else if (is_sulfonyl_s[nb]) {
                    b0 = 1.15;
                    afpsa[8] += area_px * 1.0 * ind_damp;
                } else if (is_nitro_n[nb]) {
                    b0 = 0.45;
                    afpsa[9] += area_px * 0.8;
                } else if (is_carbonyl_c[nb]) {
                    bool has_n = false, has_al = false;
                    for (int q = g->adj_off[nb]; q < g->adj_off[nb + 1]; q++) {
                        int w = g->adj_to[q];
                        if (Z[w] == 7) has_n = true;
                        if (is_arom_lac_n[w]) has_al = true;
                    }
                    if (has_al) {
                        b0 = 3.10;
                        arom_lac_pol += b0 * acc_f;
                        afpsa[5] += area_px * 1.6 * ind_damp;
                    } else if (has_n) {
                        b0 = is_urea_lac_c[nb] ? 2.55 : 2.25;
                        if (is_urea_lac_c[nb]) arom_lac_pol += 0.6 * b0 * acc_f;
                        afpsa[5] += area_px * (is_urea_lac_c[nb] ? 1.4 : 1.0) * ind_damp;
                    } else if (is_quinone_c[nb]) {
                        b0 = 1.85;
                        quinone_pol += b0 * acc_f;
                        afpsa[6] += area_px * 1.2 * ind_damp;
                    } else {
                        b0 = 1.35;
                        afpsa[6] += area_px * ind_damp;
                    }
                } else {
                    b0 = 1.2;
                    afpsa[6] += area_px * ind_damp;
                }
            } else if (nh[i] >= 1) {
                b0 = 1.05;
                int nb = (s < e) ? g->adj_to[s] : -1;
                if (nb >= 0 && (is_carboxyl_c[nb] || arom[nb])) afpsa[1] += area_px * ind_boost;
                else afpsa[0] += area_px * ind_boost;
            } else if (deg[i] == 2) {
                b0 = is_ester_o[i] ? 0.35 : (arom[i] ? 0.20 : 1.0);
                afpsa[7] += area_px * b0 * ind_damp;
            }
        } else if (Z[i] == 7) {
            if (is_nitrile_n[i]) {
                b0 = 0.90;
                afpsa[9] += area_px * ind_damp;
            } else if (is_nitro_n[i]) {
                afpsa[9] += area_px * 0.5;
            } else if (fc[i] == 0 && !is_amide_n[i]) {
                if (arom[i] && nh[i] == 0) {
                    b0 = 1.85;
                    afpsa[10] += area_px * ind_damp;
                } else if (!arom[i]) {
                    b0 = has_arom_nb ? 0.70 : 2.10;
                    afpsa[2] += area_px * (1.0 + 0.5 * (double)nh[i]) * ind_damp;
                } else if (arom[i] && nh[i] >= 1) {
                    afpsa[4] += area_px * (double)nh[i] * ind_boost;
                }
            } else if (is_amide_n[i]) {
                if (nh[i] >= 1) {
                    bool in_lac = is_arom_lac_n[i];
                    for (int p = s; p < e; p++) if (is_urea_lac_c[g->adj_to[p]]) in_lac = true;
                    afpsa[3] += area_px * (double)nh[i] * (in_lac ? 1.4 : 1.0) * ind_boost;
                }
            } else if (fc[i] > 0) {
                afpsa[2] += area_px * (1.5 + 0.5 * (double)nh[i]);
            }
        } else if (Z[i] == 9 || Z[i] == 17 || Z[i] == 35 || Z[i] == 53) {
            if (Z[i] == 9) b0 = 0.15;
            afpsa[11] += area_px * ((arom[i] || has_arom_nb) ? 1.0 : 0.7);
        }
        if (b0 > 0.0) hba_eff[i] = b0 * ind_damp * acc_f;

        double a0 = 0.0;
        if (Z[i] == 8 && nh[i] >= 1) {
            int nb = (s < e) ? g->adj_to[s] : -1;
            if (nb >= 0 && is_carboxyl_c[nb]) a0 = 0.65;
            else if (nb >= 0 && arom[nb]) a0 = 0.60;
            else a0 = 0.37 * (double)nh[i];
        } else if (Z[i] == 7 && nh[i] >= 1) {
            if (fc[i] > 0) a0 = 0.85 * (double)nh[i];
            else if (is_imide_n[i]) {
                a0 = 0.85 * (double)nh[i];
                imide_pol += a0 * ind_boost * acc_f;
                arom_lac_pol += 0.8 * a0 * acc_f;
            } else if (is_arom_lac_n[i]) {
                a0 = 0.72 * (double)nh[i];
                arom_lac_pol += a0 * ind_boost * acc_f;
            } else if (is_amide_n[i]) {
                bool in_lac = false;
                for (int p = s; p < e; p++) if (is_urea_lac_c[g->adj_to[p]]) in_lac = true;
                a0 = (in_lac ? 0.48 : 0.35) * (double)nh[i];
            } else if (arom[i]) a0 = 0.42 * (double)nh[i];
            else a0 = 0.18 * (double)nh[i];
        } else if (Z[i] == 16 && nh[i] >= 1) {
            a0 = 0.15 * (double)nh[i];
        } else if (Z[i] == 6 && nh[i] >= 1) {
            if (phi_I[i] > 0.55 || has_tr) {
                double cs = (phi_I[i] > 0.55 ? (phi_I[i] - 0.55) * 0.45 : 0.0) + (has_tr ? 0.25 : 0.0);
                lser_a_polch += (double)nh[i] * cs * acc_f;
            }
        }
        if (a0 > 0.0) hbd_eff[i] = a0 * ind_boost * acc_f;
        if (is_arom_lac_n[i]) arom_lac_cnt++;

        hb_tot[i] = hba_eff[i] + hbd_eff[i];

        /* Cavity & dispersion sums */
        if (arom[i] || is_sp2_c[i]) pi_polz += polz[i] * steric_acc[i];
        cav_disp += (polz[i] + 0.667 * (double)nh[i]) * steric_acc[i];
        double atot_i = ah + a_h_tot[i];
        cav_area_tot += atot_i;
        if (Z[i] == 7 || Z[i] == 8 || hba_eff[i] > 0.1 || hbd_eff[i] > 0.05) {
            cav_area_pol += ah + ((Z[i] == 7 || Z[i] == 8) ? a_h_tot[i] : 0.0);
        }
        exposed_logp += logp_a[i] * (0.35 + 0.65 * steric_acc[i]);

        /* Carbon / Halogen / S / P surface classes */
        if (Z[i] == 6) {
            if (phi_I[i] < 0.12) c_alkyl += atot_i;
            else if (phi_I[i] < 0.45) c_alpha += atot_i;
            else if (phi_I[i] < 0.85) c_polar += atot_i;
            else c_ewg += atot_i;
        } else if (Z[i] == 9) {
            if (has_arom_nb) f_arom += ah; else f_aliph += ah;
        } else if (Z[i] == 17 || Z[i] == 35 || Z[i] == 53) {
            if (has_arom_nb) hal_arom += ah; else hal_aliph += ah;
        } else if (Z[i] == 16 && !is_sulfonyl_s[i] && !is_sulfoxide_s[i]) {
            s_thio += ah;
        } else if (Z[i] == 15) {
            p_oxth += ah * (is_phosph_p[i] ? 1.5 : 0.7);
        }

        /* ChemSurf32 micro-type surface partition */
        if (Z[i] == 6) {
            if (is_carboxyl_c[i]) csurf[10] += atot_i;
            else if (is_carbonyl_c[i]) csurf[9] += atot_i;
            else if (is_amidine_c[i] || has_tr) csurf[11] += atot_i;
            else if (arom[i]) {
                if (has_het_nb) csurf[8] += atot_i;
                else if (nh[i] > 0) csurf[6] += atot_i;
                else csurf[7] += atot_i;
            } else if (is_sp2_c[i]) {
                csurf[5] += atot_i;
            } else {
                if (has_het_nb) csurf[4] += atot_i;
                else if (deg[i] <= 1) csurf[0] += atot_i;
                else if (deg[i] == 2) csurf[1] += atot_i;
                else if (deg[i] == 3) csurf[2] += atot_i;
                else csurf[3] += atot_i;
            }
        } else if (Z[i] == 7) {
            bool has_neg_o = false;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (Z[v] == 8 && fc[v] < 0) { has_neg_o = true; break; }
            }
            if (is_nitro_n[i] || is_nitrile_n[i]) csurf[20] += atot_i;
            else if (fc[i] > 0 && !has_neg_o) csurf[21] += atot_i;
            else if (is_arom_lac_n[i]) csurf[17] += atot_i;
            else if (is_amide_n[i]) csurf[nh[i] >= 1 ? 15 : 16] += atot_i;
            else if (arom[i]) csurf[nh[i] >= 1 ? 19 : 18] += atot_i;
            else if (has_arom_nb) csurf[14] += atot_i;
            else csurf[deg[i] <= 2 ? 12 : 13] += atot_i;
        } else if (Z[i] == 8) {
            if (deg[i] == 1 && (fc[i] == -1 || has_do)) {
                int nb = (s < e) ? g->adj_to[s] : -1;
                if (nb >= 0 && (is_sulfonyl_s[nb] || is_sulfoxide_s[nb] || is_phosph_p[nb] || is_nitro_n[nb]))
                    csurf[28] += atot_i;
                else if (nb >= 0 && is_carbonyl_c[nb]) {
                    bool hn = false;
                    for (int q = g->adj_off[nb]; q < g->adj_off[nb + 1]; q++) if (Z[g->adj_to[q]] == 7) { hn = true; break; }
                    csurf[hn ? 24 : 25] += atot_i;
                } else csurf[25] += atot_i;
            } else if (nh[i] >= 1) {
                int nb = (s < e) ? g->adj_to[s] : -1;
                csurf[(nb >= 0 && (is_carboxyl_c[nb] || arom[nb])) ? 23 : 22] += atot_i;
            } else {
                csurf[(is_ester_o[i] || arom[i] || has_arom_nb) ? 27 : 26] += atot_i;
            }
        } else if (Z[i] == 9) {
            csurf[has_arom_nb ? 29 : 30] += atot_i;
        } else if (Z[i] == 17 || Z[i] == 35 || Z[i] == 53) {
            csurf[30] += atot_i;
        } else if (Z[i] == 15 || Z[i] == 16) {
            csurf[31] += atot_i;
        }
    }

    /* ---- 6. Hammett-Taft Micro-pKa, Multi-pH Speciation & Boltzmann q74 ---- */
    double stack_pka[2 * QORIG_STACK_ATOMS];
    double* pka_buf = (n <= QORIG_STACK_ATOMS)
        ? stack_pka
        : (double*)malloc(2u * (size_t)n * sizeof(double));
    double* acid_pkas = pka_buf;
    double* base_pkas = pka_buf + n;
    int n_acid = 0, n_base = 0;
    int perm_cat = 0, dipolar_ox = 0;
    if (pka_buf) {
        for (int i = 0; i < n; i++) {
            int s = g->adj_off[i], e = g->adj_off[i + 1];
            if (Z[i] == 7 && fc[i] > 0) {
                bool has_neg_o = false;
                for (int p = s; p < e; p++) if (Z[g->adj_to[p]] == 8 && fc[g->adj_to[p]] < 0) { has_neg_o = true; break; }
                if (has_neg_o) { if (!is_nitro_n[i]) dipolar_ox++; }
                else if (nh[i] == 0) perm_cat += fc[i];
                else {
                    base_pkas[n_base] = qo_clamp(10.2 - 2.3 * phi_I[i], 0.0, 14.5);
                    base_sites[n_base++] = i;
                }
            } else if (Z[i] == 16 && fc[i] > 0) {
                bool has_neg_o = false;
                for (int p = s; p < e; p++) if (Z[g->adj_to[p]] == 8 && fc[g->adj_to[p]] < 0) { has_neg_o = true; break; }
                if (has_neg_o) dipolar_ox++;
                else perm_cat += fc[i];
            } else if (is_sulfoxide_s[i]) {
                dipolar_ox++;
            }

            /* Acidic sites */
            if (Z[i] == 8 && deg[i] == 1 && (nh[i] == 1 || fc[i] == -1) && s < e) {
                int c_nb = g->adj_to[s];
                if (is_carboxyl_c[c_nb]) {
                    double dp = phi_I[c_nb] - 0.76;
                    if (dp < -0.5) dp = -0.5;
                    acid_pkas[n_acid] = qo_clamp(4.75 - 1.85 * dp, 0.5, 10.0);
                    acid_sites[n_acid++] = i;
                } else if (Z[c_nb] == 16 && is_sulfonyl_s[c_nb]) {
                    acid_pkas[n_acid] = 0.5; acid_sites[n_acid++] = i;
                } else if (Z[c_nb] == 15) {
                    acid_pkas[n_acid] = 2.1; acid_sites[n_acid++] = i;
                } else if (arom[c_nb]) {
                    acid_pkas[n_acid] = qo_clamp(9.95 - 3.0 * phi_I[c_nb], 1.0, 12.5);
                    acid_sites[n_acid++] = i;
                } else if (is_sp2_c[c_nb]) {
                    acid_pkas[n_acid] = qo_clamp(8.0 - 2.5 * phi_I[c_nb], 1.5, 11.5);
                    acid_sites[n_acid++] = i;
                }
            } else if (Z[i] == 7 && nh[i] >= 1 && fc[i] == 0) {
                int nc = 0, ns = 0, nar_n = 0;
                bool has_ar = false;
                for (int p = s; p < e; p++) {
                    int v = g->adj_to[p];
                    if (is_carbonyl_c[v]) nc++;
                    if (is_sulfonyl_s[v]) ns++;
                    if (arom[v]) { has_ar = true; if (Z[v] == 7) nar_n++; }
                }
                if (nc >= 1 && ns >= 1) {
                    acid_pkas[n_acid] = qo_clamp(4.5 - 1.5 * (phi_I[i] - 0.95), 2.0, 8.0);
                    acid_sites[n_acid++] = i;
                } else if (ns >= 2) {
                    acid_pkas[n_acid] = 2.5; acid_sites[n_acid++] = i;
                } else if (ns == 1) {
                    double bp = has_ar ? 8.2 : 10.1;
                    acid_pkas[n_acid] = qo_clamp(bp - 2.0 * (phi_I[i] - 0.60), 4.5, 12.0);
                    acid_sites[n_acid++] = i;
                } else if (nc >= 2) {
                    acid_pkas[n_acid] = qo_clamp(9.2 - 2.0 * (phi_I[i] - 0.70), 4.0, 11.5);
                    acid_sites[n_acid++] = i;
                } else if (arom[i] && in_ring[i] && nar_n >= 2) {
                    acid_pkas[n_acid] = 4.8; acid_sites[n_acid++] = i;
                }
            } else if (Z[i] == 6 && nh[i] >= 1 && !arom[i]) {
                int ewg = 0;
                for (int p = s; p < e; p++) {
                    int v = g->adj_to[p];
                    if (is_carbonyl_c[v] || is_sulfonyl_s[v]) ewg++;
                }
                if (ewg >= 2) {
                    acid_pkas[n_acid] = qo_clamp(5.2 - 1.8 * phi_I[i], 2.5, 10.0);
                    acid_sites[n_acid++] = i;
                }
            } else if (Z[i] == 16 && deg[i] == 1 && nh[i] == 1 && s < e) {
                int c_nb = g->adj_to[s];
                double bp = arom[c_nb] ? 6.5 : 10.2;
                acid_pkas[n_acid] = qo_clamp(bp - 2.0 * phi_I[c_nb], 3.5, 11.5);
                acid_sites[n_acid++] = i;
            }

            /* Basic sites */
            if (Z[i] == 7 && fc[i] == 0 && !is_amide_n[i] && !is_nitro_n[i] && !is_nitrile_n[i]) {
                bool is_amid = false, is_guan = false;
                for (int p = s; p < e; p++) {
                    int v = g->adj_to[p];
                    if (Z[v] == 6 && !arom[v]) {
                        int nn = 0;
                        bool hdn = false;
                        for (int q = g->adj_off[v]; q < g->adj_off[v + 1]; q++) {
                            if (Z[g->adj_to[q]] == 7) {
                                nn++;
                                if (g->adj_bo[q] == 2.0) hdn = true;
                            }
                        }
                        if (hdn && nn >= 3) is_guan = true;
                        else if (hdn && nn == 2) is_amid = true;
                    }
                }
                if (is_guan) {
                    base_pkas[n_base] = qo_clamp(13.0 - 1.8 * phi_I[i], 6.0, 14.5);
                    base_sites[n_base++] = i;
                } else if (is_amid) {
                    base_pkas[n_base] = qo_clamp(11.2 - 2.0 * phi_I[i], 5.0, 13.5);
                    base_sites[n_base++] = i;
                } else if (!arom[i]) {
                    bool has_ar = false, has_dc = false;
                    for (int p = s; p < e; p++) {
                        int v = g->adj_to[p];
                        if (arom[v]) has_ar = true;
                        if (Z[v] == 6 && g->adj_bo[p] == 2.0) has_dc = true;
                    }
                    double bp = has_dc ? 6.5 : (has_ar ? 4.7 : (deg[i] == 2 ? 10.7 : (deg[i] == 1 ? 10.5 : 9.9)));
                    double pka = bp - 2.5 * phi_I[i];
                    if (pka > 1.0) {
                        base_pkas[n_base] = qo_clamp(pka, 1.0, 13.0);
                        base_sites[n_base++] = i;
                    }
                } else if (arom[i] && nh[i] == 0 && deg[i] == 2) {
                    const int16_t* di = dist + (size_t)i * (size_t)n;
                    int rn_d2 = 0;
                    bool hnh_d2 = false, h_ex_n = false;
                    for (int j = 0; j < n; j++) {
                        if (j == i) continue;
                        int d = di[j];
                        if (d == 2 && Z[j] == 7 && arom[j]) {
                            rn_d2++;
                            if (nh[j] > 0) hnh_d2 = true;
                        }
                        if ((d == 2 || d == 4) && Z[j] == 7 && !arom[j] && !is_amide_n[j]) {
                            h_ex_n = true;
                        }
                    }
                    double bp = hnh_d2 ? 7.0 : (rn_d2 >= 1 ? 2.0 : 5.2);
                    if (h_ex_n) bp += 2.0;
                    double pka = bp - 2.2 * phi_I[i];
                    if (pka > 0.5) {
                        base_pkas[n_base] = qo_clamp(pka, 0.5, 11.5);
                        base_sites[n_base++] = i;
                    }
                }
            }
        }
    }

    double pka_acid_min = 14.0, pka_base_max = 0.0, acid_str_sum = 0.0, base_str_sum = 0.0;
    double anion_frac = 0.0, cation_frac = (double)perm_cat, neut_frac = (perm_cat > 0) ? 0.0 : 1.0;
    double ir_74 = 0.0, ir_50 = 0.0, ir_65 = 0.0, ir_90 = 0.0, ir_69 = 0.0, ir_79 = 0.0;

    memcpy(q74, q_tot, (size_t)n * sizeof(double));
    memset(r_base, 0, (size_t)n * sizeof(double));
    memset(r_acid, 0, (size_t)n * sizeof(double));

    double ion_wt_born = 0.0, ion_wt_sum = 0.0;

    for (int k = 0; k < n_acid; k++) {
        double pa = acid_pkas[k];
        int si = acid_sites[k];
        if (pa < pka_acid_min) pka_acid_min = pa;
        if (pa < 12.0) acid_str_sum += (12.0 - pa);
        double p_an = 1.0 / (1.0 + qo_pow10_clamped(pa - 7.4, -10.0, 10.0));
        anion_frac += p_an;
        neut_frac *= 1.0 / (1.0 + qo_pow10_clamped(7.4 - pa, -10.0, 10.0));
        ir_74 += qo_pow10_clamped(7.4 - pa, -6.0, 6.0);
        ir_50 += qo_pow10_clamped(5.0 - pa, -6.0, 6.0);
        ir_65 += qo_pow10_clamped(6.5 - pa, -6.0, 6.0);
        ir_90 += qo_pow10_clamped(9.0 - pa, -6.0, 6.0);
        ir_69 += qo_pow10_clamped(6.9 - pa, -6.0, 6.0);
        ir_79 += qo_pow10_clamped(7.9 - pa, -6.0, 6.0);

        double ra = (11.0 - pa) / 7.0;
        if (ra > r_acid[si]) r_acid[si] = ra;

        double dq = (fc[si] == 0) ? p_an : -(1.0 - p_an);
        int shared[8]; int nsh = 0;
        shared[nsh++] = si;
        if (Z[si] == 8 && deg[si] == 1 && g->adj_off[si] < g->adj_off[si + 1]) {
            int c_nb = g->adj_to[g->adj_off[si]];
            if (is_carboxyl_c[c_nb]) {
                for (int q = g->adj_off[c_nb]; q < g->adj_off[c_nb + 1] && nsh < 8; q++) {
                    int w = g->adj_to[q];
                    if (w != si && Z[w] == 8 && deg[w] == 1) shared[nsh++] = w;
                }
            }
        }
        for (int u = 0; u < nsh; u++) q74[shared[u]] -= dq / (double)nsh;
        ion_wt_born += p_an * r_born[si];
        ion_wt_sum  += p_an;
    }

    for (int k = 0; k < n_base; k++) {
        double pb = base_pkas[k];
        int si = base_sites[k];
        if (pb > pka_base_max) pka_base_max = pb;
        if (pb > 2.0) base_str_sum += (pb - 2.0);
        double p_cat = 1.0 / (1.0 + qo_pow10_clamped(7.4 - pb, -10.0, 10.0));
        cation_frac += p_cat;
        neut_frac *= 1.0 / (1.0 + qo_pow10_clamped(pb - 7.4, -10.0, 10.0));
        ir_74 += qo_pow10_clamped(pb - 7.4, -6.0, 6.0);
        ir_50 += qo_pow10_clamped(pb - 5.0, -6.0, 6.0);
        ir_65 += qo_pow10_clamped(pb - 6.5, -6.0, 6.0);
        ir_90 += qo_pow10_clamped(pb - 9.0, -6.0, 6.0);
        ir_69 += qo_pow10_clamped(pb - 6.9, -6.0, 6.0);
        ir_79 += qo_pow10_clamped(pb - 7.9, -6.0, 6.0);

        double rb = (pb - 3.0) / 7.0;
        if (rb > r_base[si]) r_base[si] = rb;

        double dq = (fc[si] == 0) ? p_cat : -(1.0 - p_cat);
        int shared[8]; int nsh = 0;
        shared[nsh++] = si;
        for (int p = g->adj_off[si]; p < g->adj_off[si + 1]; p++) {
            int v = g->adj_to[p];
            if (Z[v] == 6 && !arom[v]) {
                int ns[8]; int n_ns = 0;
                bool hdn = false;
                for (int q = g->adj_off[v]; q < g->adj_off[v + 1]; q++) {
                    int w = g->adj_to[q];
                    if (Z[w] == 7) {
                        if (n_ns < 8) ns[n_ns++] = w;
                        if (g->adj_bo[q] == 2.0) hdn = true;
                    }
                }
                if (hdn && n_ns >= 2) {
                    nsh = n_ns;
                    for (int u = 0; u < nsh; u++) shared[u] = ns[u];
                    break;
                }
            }
        }
        for (int u = 0; u < nsh; u++) q74[shared[u]] += dq / (double)nsh;
        ion_wt_born += p_cat * r_born[si];
        ion_wt_sum  += p_cat;
    }

    for (int i = 0; i < n; i++) {
        if ((Z[i] == 7 || Z[i] == 16) && fc[i] > 0) {
            bool hno = false;
            for (int p = g->adj_off[i]; p < g->adj_off[i + 1]; p++)
                if (Z[g->adj_to[p]] == 8 && fc[g->adj_to[p]] < 0) { hno = true; break; }
            if (!hno && r_base[i] < 1.2) r_base[i] = 1.2;
        }
    }

    double pen_ox = -2.2 * (double)perm_cat - 1.0 * (double)dipolar_ox;
    double hh_sh_74 = qo_clamp(-log10(1.0 + ir_74) + pen_ox, -6.0, 0.0);
    double hh_sh_50 = qo_clamp(-log10(1.0 + ir_50) + pen_ox, -6.0, 0.0);
    double hh_sh_65 = qo_clamp(-log10(1.0 + ir_65) + pen_ox, -6.0, 0.0);
    double hh_sh_90 = qo_clamp(-log10(1.0 + ir_90) + pen_ox, -6.0, 0.0);
    double hh_sh_69 = qo_clamp(-log10(1.0 + ir_69) + pen_ox, -6.0, 0.0);
    double hh_sh_79 = qo_clamp(-log10(1.0 + ir_79) + pen_ox, -6.0, 0.0);

    /* Zwitterion proximity & Acid-Base chelation */
    double zwit_prox = 0.0, acid_base_chelate = 0.0;
    for (int a = 0; a < n_acid; a++) {
        int sa = acid_sites[a];
        double p_an = 1.0 / (1.0 + qo_pow10_clamped(acid_pkas[a] - 7.4, -10.0, 10.0));
        for (int b = 0; b < n_base; b++) {
            int sb = base_sites[b];
            int d = dist[(size_t)sa * (size_t)n + (size_t)sb];
            if (d == 3 || d == 4) acid_base_chelate += 1.0 / ((double)d - 1.5);
            if (p_an >= 0.05 && d > 0) {
                double p_cat = 1.0 / (1.0 + qo_pow10_clamped(7.4 - base_pkas[b], -10.0, 10.0));
                if (p_cat >= 0.05) {
                    double zp = (p_an * p_cat) / (1.0 + 0.5 * (double)d);
                    if (zp > zwit_prox) zwit_prox = zp;
                }
            }
        }
    }

    /* Permutation-invariant tie-averaged strongest base / acid / HBD / HBA site stats */
    double base_shield = 0.0, base_phi = 0.0, acid_shield = 0.0;
    if (n_base > 0) {
        int cnt = 0;
        for (int k = 0; k < n_base; k++) {
            if (base_pkas[k] >= pka_base_max - 1e-9) {
                int s = base_sites[k];
                base_shield += (double)deg[s] + 0.6 * (double)n2_arr[s] + 0.3 * (double)n3_arr[s];
                base_phi += phi_I[s];
                cnt++;
            }
        }
        if (cnt > 0) { base_shield /= (double)cnt; base_phi /= (double)cnt; }
    }
    if (n_acid > 0) {
        int cnt = 0;
        for (int k = 0; k < n_acid; k++) {
            if (acid_pkas[k] <= pka_acid_min + 1e-9) {
                int s = acid_sites[k];
                acid_shield += (double)deg[s] + 0.6 * (double)n2_arr[s] + 0.3 * (double)n3_arr[s];
                cnt++;
            }
        }
        if (cnt > 0) acid_shield /= (double)cnt;
    }

    /* ---- 7. pH-7.4 COSMO-2D & GB-2D Self + Local HB Convolution + Warhead Environments ---- */
    double c74_mpos = 0.0, c74_mneg = 0.0, c74_hbd = 0.0, c74_hba = 0.0;
    double gb_self_n = 0.0, gb_self_pi = 0.0, gb_self_74 = 0.0;
    double hba_sum = 0.0, hbd_sum = 0.0, hba_max = 0.0, hbd_max = 0.0;
    double max_rbase = 0.0;
    for (int i = 0; i < n; i++) {
        gb_self_n  += -0.5 * (q_tot[i] * q_tot[i]) / r_born[i];
        gb_self_pi += -0.5 * (q_pi[i]  * q_pi[i])  / r_vdw[i];
        gb_self_74 += -0.5 * (q74[i]   * q74[i])   / r_born[i];
        hba_sum += hba_eff[i];
        hbd_sum += hbd_eff[i];
        if (hba_eff[i] > hba_max) hba_max = hba_eff[i];
        if (hbd_eff[i] > hbd_max) hbd_max = hbd_eff[i];
        if (r_base[i]  > max_rbase) max_rbase = r_base[i];

        double ah = a_heavy[i];
        double denom_a = ah > 6.0 ? ah : 6.0;
        double s74 = qo_clamp(100.0 * q74[i] / denom_a, -6.0, 6.0);
        if (s74 >= 0.0) {
            c74_mpos += ah * s74 * s74;
            if (s74 > 0.95) c74_hbd += ah * (s74 - 0.95);
        } else {
            c74_mneg += ah * s74 * s74;
            if (-s74 > 0.95) c74_hba += ah * (-s74 - 0.95);
        }
        if (nh[i] > 0) {
            double dq_pos = q74[i] > q_tot[i] ? (q74[i] - q_tot[i]) : 0.0;
            double sh74 = qo_clamp(100.0 * (q_h_tot[i] + 0.35 * dq_pos) / 7.2, -6.0, 6.0);
            if (sh74 >= 0.0) {
                c74_mpos += a_h_tot[i] * sh74 * sh74;
                if (sh74 > 0.95) c74_hbd += a_h_tot[i] * (sh74 - 0.95);
            } else {
                c74_mneg += a_h_tot[i] * sh74 * sh74;
            }
        }
    }

    /* HBConv1_Max & HBConv1_Top2 */
    double hb1_max1 = 0.0, hb1_max2 = 0.0;
    for (int i = 0; i < n; i++) {
        double rdi = deg[i] > 0 ? 1.0 / sqrt((double)deg[i]) : 0.0;
        double nb_sum = 0.0;
        for (int p = g->adj_off[i]; p < g->adj_off[i + 1]; p++) {
            int v = g->adj_to[p];
            if (deg[v] > 0) nb_sum += hb_tot[v] / sqrt((double)deg[v]);
        }
        double h1 = 0.5 * hb_tot[i] + 0.5 * rdi * nb_sum;
        if (h1 >= hb1_max1) { hb1_max2 = hb1_max1; hb1_max1 = h1; }
        else if (h1 > hb1_max2) { hb1_max2 = h1; }
    }
    double hb1_top2 = (n >= 2) ? 0.5 * (hb1_max1 + hb1_max2) : hb1_max1;

    /* Tie-averaged Warhead Local Micro-Environments & Alpha-Steric Crowding */
    double b_lp = 0.0, b_ph = 0.0, b_gb = 0.0, b_rf = 0.0;
    double b_adeg = 0.0, b_aquat = 0.0, b_vd2 = 0.0, b_vd3 = 0.0, b_ewg2 = 0.0;
    if (max_rbase > 0.05) {
        int cnt = 0;
        for (int c = 0; c < n; c++) {
            if (r_base[c] < max_rbase - 1e-9) continue;
            const int16_t* dc = dist + (size_t)c * (size_t)n;
            double lp = 0.0, gb = 0.0, vd2 = 0.0, vd3 = 0.0, ewg2 = 0.0;
            int nb2 = 0, ring2 = 0;
            for (int j = 0; j < n; j++) {
                int d = dc[j];
                if (d >= 0 && d <= 2) {
                    lp += logp_a[j];
                    gb += -0.5 * (q74[j] * q74[j]) / r_born[j];
                    if (in_ring[j]) ring2++;
                    nb2++;
                }
                if (d >= 1 && d <= 2) {
                    vd2 += vdw_vol[j];
                    if (sig_atom[j] > 0.0) ewg2 += sig_atom[j];
                }
                if (d >= 1 && d <= 3) vd3 += vdw_vol[j];
            }
            int md = 0, nq = 0;
            for (int p = g->adj_off[c]; p < g->adj_off[c + 1]; p++) {
                int v = g->adj_to[p];
                if (deg[v] > md) md = deg[v];
                if (deg[v] >= 4) nq++;
            }
            b_lp += lp; b_ph += phi_I[c]; b_gb += gb;
            b_rf += nb2 > 0 ? (double)ring2 / (double)nb2 : 0.0;
            b_adeg += (double)md; b_aquat += (double)nq;
            b_vd2 += vd2; b_vd3 += vd3; b_ewg2 += ewg2;
            cnt++;
        }
        if (cnt > 0) {
            double ic = 1.0 / (double)cnt;
            b_lp *= ic; b_ph *= ic; b_gb *= ic; b_rf *= ic;
            b_adeg *= ic; b_aquat *= ic; b_vd2 *= ic; b_vd3 *= ic; b_ewg2 *= ic;
        }
    }

    double d_lp = 0.0, d_ph = 0.0, d_acc = 0.0, d_vd2 = 0.0, d_adeg = 0.0;
    if (hbd_max > 0.05) {
        int cnt = 0;
        for (int c = 0; c < n; c++) {
            if (hbd_eff[c] < hbd_max - 1e-9) continue;
            const int16_t* dc = dist + (size_t)c * (size_t)n;
            double lp = 0.0, vd2 = 0.0;
            for (int j = 0; j < n; j++) {
                int d = dc[j];
                if (d >= 0 && d <= 2) lp += logp_a[j];
                if (d >= 1 && d <= 2) vd2 += vdw_vol[j];
            }
            int md = 0;
            for (int p = g->adj_off[c]; p < g->adj_off[c + 1]; p++) {
                int v = g->adj_to[p];
                if (deg[v] > md) md = deg[v];
            }
            d_lp += lp; d_ph += phi_I[c]; d_acc += steric_acc[c];
            d_vd2 += vd2; d_adeg += (double)md;
            cnt++;
        }
        if (cnt > 0) {
            double ic = 1.0 / (double)cnt;
            d_lp *= ic; d_ph *= ic; d_acc *= ic; d_vd2 *= ic; d_adeg *= ic;
        }
    }

    double a_lp = 0.0, a_ph = 0.0, a_acc = 0.0;
    if (hba_max > 0.10) {
        int cnt = 0;
        for (int c = 0; c < n; c++) {
            if (hba_eff[c] < hba_max - 1e-9) continue;
            const int16_t* dc = dist + (size_t)c * (size_t)n;
            double lp = 0.0;
            for (int j = 0; j < n; j++) if (dc[j] >= 0 && dc[j] <= 2) lp += logp_a[j];
            a_lp += lp; a_ph += phi_I[c]; a_acc += steric_acc[c];
            cnt++;
        }
        if (cnt > 0) {
            double ic = 1.0 / (double)cnt;
            a_lp *= ic; a_ph *= ic; a_acc *= ic;
        }
    }

    /* ---- 8. Ring Systems, Aromatic Ring Contrast, Macrocycle & Sub-Pattern Classification ---- */
    for (int i = 0; i < n; i++) ring_sys_id[i] = -1;
    int n_rsys = 0;
    double macro_max = 0.0, ring_het_max = 0.0, fused_atom_frac = 0.0;
    int ar_ring_cnt = 0, ar_hetero_cnt = 0, ar_max_fused = 0;
    double ar_phi_min = 0.0, ar_phi_max = 0.0, ar_q_min = 0.0, ar_q_max = 0.0, ar_polz_max = 0.0;
    double tr_ar_ortho = 0.0, tr_ar_meta = 0.0, tr_ar_para = 0.0, tr_het_ar = 0.0;

    if (mol->rings_computed && mol->num_rings > 0) {
        int nr = mol->num_rings;
        uint8_t vis_r_stack[256];
        uint8_t* vis_r = (nr <= 256) ? vis_r_stack : (uint8_t*)calloc((size_t)nr, 1);
        int* r_stack = (nr <= 256) ? NULL : (int*)malloc((size_t)nr * sizeof(int));
        int r_stack_s[256];
        int* stk = r_stack ? r_stack : r_stack_s;

        /* Ring membership count per heavy atom (reuse idx_tmp) */
        memset(idx_tmp, 0, (size_t)n * sizeof(int));
        for (int r = 0; r < nr; r++) {
            const ring_t* rg = &mol->rings[r];
            int rl = rg->size;
            if (rl >= 9 && (double)rl > macro_max) macro_max = (double)rl;
            int het_c = 0;
            bool all_ar = (rl > 0);
            double rp = 0.0, rq = 0.0, rpol = 0.0;
            int subs[6]; int nsub = 0;
            for (int k = 0; k < rl; k++) {
                int hi = g->a2h[rg->atoms[k]];
                if (hi < 0) { all_ar = false; continue; }
                idx_tmp[hi]++;
                if (Z[hi] != 6) het_c++;
                if (!arom[hi]) all_ar = false;
                rp += phi_I[hi];
                rq += q_tot[hi];
                rpol += polz[hi];
                if (rl == 6 && deg[hi] >= 3 && nsub < 6) subs[nsub++] = k;
            }
            if ((double)het_c > ring_het_max) ring_het_max = (double)het_c;
            if (all_ar) {
                double mp = rp / (double)rl;
                double mq = rq / (double)rl;
                if (ar_ring_cnt == 0) {
                    ar_phi_min = ar_phi_max = mp;
                    ar_q_min = ar_q_max = mq;
                    ar_polz_max = rpol;
                } else {
                    if (mp < ar_phi_min) ar_phi_min = mp;
                    if (mp > ar_phi_max) ar_phi_max = mp;
                    if (mq < ar_q_min)   ar_q_min   = mq;
                    if (mq > ar_q_max)   ar_q_max   = mq;
                    if (rpol > ar_polz_max) ar_polz_max = rpol;
                }
                ar_ring_cnt++;
                if (het_c > 0) {
                    ar_hetero_cnt++;
                    tr_het_ar += (rl == 5) ? 1.0 : 0.7;
                }
                if (rl == 6) {
                    for (int a = 0; a < nsub; a++) {
                        for (int b = a + 1; b < nsub; b++) {
                            int sep = subs[b] - subs[a];
                            if (sep > 3) sep = 6 - sep;
                            if (sep == 1) tr_ar_ortho += 1.0;
                            else if (sep == 2) tr_ar_meta += 1.0;
                            else if (sep == 3) tr_ar_para += 1.0;
                        }
                    }
                }
            }
        }
        int n_ra = 0, n_fused = 0;
        for (int i = 0; i < n; i++) {
            if (in_ring[i]) { n_ra++; if (idx_tmp[i] >= 2) n_fused++; }
        }
        if (n_ra > 0) fused_atom_frac = (double)n_fused / (double)n_ra;

        /* Connected components of rings -> ring_sys_id & ar_max_fused */
        if (vis_r) {
            memset(vis_r, 0, (size_t)nr);
            for (int r = 0; r < nr; r++) {
                if (vis_r[r]) continue;
                int top = 0;
                stk[top++] = r;
                vis_r[r] = 1;
                while (top > 0) {
                    int cur = stk[--top];
                    const ring_t* rc = &mol->rings[cur];
                    for (int k = 0; k < rc->size; k++) {
                        int hi = g->a2h[rc->atoms[k]];
                        if (hi >= 0) ring_sys_id[hi] = n_rsys;
                    }
                    for (int m = 0; m < nr; m++) {
                        if (vis_r[m]) continue;
                        const ring_t* rm = &mol->rings[m];
                        bool share = false;
                        for (int k1 = 0; k1 < rc->size && !share; k1++) {
                            for (int k2 = 0; k2 < rm->size; k2++) {
                                if (rc->atoms[k1] == rm->atoms[k2]) { share = true; break; }
                            }
                        }
                        if (share) { vis_r[m] = 1; stk[top++] = m; }
                    }
                }
                n_rsys++;
            }

            /* Max fused aromatic system size */
            memset(vis_r, 0, (size_t)nr);
            for (int r = 0; r < nr; r++) {
                if (vis_r[r]) continue;
                const ring_t* rr = &mol->rings[r];
                bool all_ar = (rr->size > 0);
                for (int k = 0; k < rr->size; k++) {
                    int hi = g->a2h[rr->atoms[k]];
                    if (hi < 0 || !arom[hi]) { all_ar = false; break; }
                }
                if (!all_ar) { vis_r[r] = 1; continue; }
                memset(idx_tmp, 0, (size_t)n * sizeof(int));
                int top = 0;
                stk[top++] = r;
                vis_r[r] = 1;
                while (top > 0) {
                    int cur = stk[--top];
                    const ring_t* rc = &mol->rings[cur];
                    for (int k = 0; k < rc->size; k++) {
                        int hi = g->a2h[rc->atoms[k]];
                        if (hi >= 0) idx_tmp[hi] = 1;
                    }
                    for (int m = 0; m < nr; m++) {
                        if (vis_r[m]) continue;
                        const ring_t* rm = &mol->rings[m];
                        bool mar = (rm->size > 0);
                        for (int k = 0; k < rm->size; k++) {
                            int hi = g->a2h[rm->atoms[k]];
                            if (hi < 0 || !arom[hi]) { mar = false; break; }
                        }
                        if (!mar) { vis_r[m] = 1; continue; }
                        bool share = false;
                        for (int k1 = 0; k1 < rc->size && !share; k1++) {
                            for (int k2 = 0; k2 < rm->size; k2++) {
                                if (rc->atoms[k1] == rm->atoms[k2]) { share = true; break; }
                            }
                        }
                        if (share) { vis_r[m] = 1; stk[top++] = m; }
                    }
                }
                int ucnt = 0;
                for (int i = 0; i < n; i++) ucnt += idx_tmp[i];
                if (ucnt > ar_max_fused) ar_max_fused = ucnt;
            }
            if (vis_r != vis_r_stack) free(vis_r);
        }
        if (r_stack) free(r_stack);
    }

    /* ---- 9. 3-Zone Murcko Core/Linker/Terminal Decomposition (O(n) leaf peeling!) ---- */
    {
        int head = 0, tail = 0;
        for (int i = 0; i < n; i++) {
            rem_deg[i] = deg[i];
            if (rem_deg[i] <= 1 && !in_ring[i]) q_bfs[tail++] = i;
        }
        while (head < tail) {
            int u = q_bfs[head++];
            if (peeled[u] || in_ring[u]) continue;
            peeled[u] = 1;
            for (int p = g->adj_off[u]; p < g->adj_off[u + 1]; p++) {
                int v = g->adj_to[p];
                if (!peeled[v] && !in_ring[v]) {
                    if (--rem_deg[v] <= 1) q_bfs[tail++] = v;
                }
            }
        }
        int z_cnt[3] = {0};
        double z_lp[3] = {0}, z_hba[3] = {0}, z_hbd[3] = {0}, z_base[3] = {0}, z_surf[3] = {0}, z_aq[3] = {0};
        for (int i = 0; i < n; i++) {
            int z = in_ring[i] ? 0 : (peeled[i] ? 2 : 1);
            z_cnt[z]++;
            z_lp[z]   += logp_a[i];
            z_hba[z]  += hba_eff[i];
            z_hbd[z]  += hbd_eff[i];
            z_base[z] += r_base[i];
            z_surf[z] += a_heavy[i];
            z_aq[z]   += fabs(q_tot[i]);
        }
        for (int z = 0; z < 3; z++) {
            int base_o = QO_Zone_Ring_Frac + z * 7;
            if (z_cnt[z] > 0) {
                values[base_o + 0].d = (double)z_cnt[z] / (double)n;
                values[base_o + 1].d = z_lp[z];
                values[base_o + 2].d = z_hba[z];
                values[base_o + 3].d = z_hbd[z];
                values[base_o + 4].d = z_base[z];
                values[base_o + 5].d = z_surf[z];
                values[base_o + 6].d = z_aq[z] / (double)z_cnt[z];
            }
        }
    }

    /* ---- 10. Bond-Level Sums, Atom Classes (atype & tcls), GIN/WL-1 & WL-2, Chebyshev GFT ---- */
    double bond_dip_sq = 0.0, n_amide_bonds = 0.0;
    int link_bonds = 0, link_rot = 0;
    for (int u = 0; u < n; u++) {
        bool u_link = (!in_ring[u] && !peeled[u]);
        for (int p = g->adj_off[u]; p < g->adj_off[u + 1]; p++) {
            int v = g->adj_to[p];
            if (v <= u) continue;
            double bo = g->adj_bo[p];
            double bl = qo_bond_len(Z[u], Z[v], bo);
            double dq = q_tot[u] - q_tot[v];
            bond_dip_sq += (dq * bl) * (dq * bl);
            if ((is_carbonyl_c[u] && is_amide_n[v]) || (is_carbonyl_c[v] && is_amide_n[u]))
                n_amide_bonds += 1.0;

            bool v_link = (!in_ring[v] && !peeled[v]);
            if ((u_link || v_link) && !(in_ring[u] && in_ring[v])) {
                /* Check if bond is non-ring */
                const atom_t* au = &mol->atoms[g->h2a[u]];
                bool b_in_ring = false;
                for (int k = 0; k < au->num_neighbors; k++) {
                    if (au->neighbors[k] == g->h2a[v]) {
                        b_in_ring = mol->bonds[au->neighbor_bonds[k]].in_ring;
                        break;
                    }
                }
                if (!b_in_ring) {
                    link_bonds++;
                    if (bo == 1.0 && deg[u] > 1 && deg[v] > 1 &&
                        !(is_amide_n[u] && is_carbonyl_c[v]) &&
                        !(is_amide_n[v] && is_carbonyl_c[u])) {
                        link_rot++;
                    }
                }
            }
        }
    }
    double rot_frac_linker = (link_bonds > 0) ? (double)link_rot / (double)link_bonds : 0.0;

    /* Exact McGowan V & Excess Refractivity E */
    double mcg_sum = (double)tot_h * 8.71;
    for (int i = 0; i < n; i++) mcg_sum += qo_mcgowan_v(Z[i]);
    double mcgowan_v = (mcg_sum - 6.56 * (double)(g->heavy_edges + tot_h)) / 100.0;
    double lser_e = mr_tot / 10.0 - 2.832 * mcgowan_v + 0.526;
    if (lser_e < -0.5) lser_e = -0.5;

    /* Classify atype (SubPair 0..7) & tcls (TopoTorsion 0..7) + local motif counters */
    double gem_poly_o = 0.0, gem_poly_n = 0.0, sp3_ch_br = 0.0, sp3_quat_br = 0.0;
    double cf_gem_cnt = 0.0, sp3_bridge = 0.0, pol_nb_sum = 0.0;
    int pol_nb_cnt = 0, n_ring_atoms = 0, n_ring_het = 0;
    double tr_cyc_am = 0.0, tr_acyc_am = 0.0, tr_ba_br = 0.0, tr_ba_qt = 0.0;
    double tr_hea = 0.0, tr_stat = 0.0, tr_sulf = 0.0, tr_sec_am = 0.0;
    double tr_tert_am = 0.0, tr_urea = 0.0, tr_arf = 0.0, tr_al_rn = 0.0;

    for (int i = 0; i < n; i++) {
        int s = g->adj_off[i], e = g->adj_off[i + 1];
        if (in_ring[i]) { n_ring_atoms++; if (Z[i] != 6) n_ring_het++; }
        if (Z[i] == 7 || Z[i] == 8) {
            for (int p = s; p < e; p++) { pol_nb_sum += (double)deg[g->adj_to[p]]; pol_nb_cnt++; }
        }
        int n_o = 0, n_n = 0, n_nf = 0, n_fcl = 0;
        bool has_tr = false, has_do = false;
        for (int p = s; p < e; p++) {
            int v = g->adj_to[p];
            if (Z[v] == 8) n_o++;
            if (Z[v] == 7) { n_n++; n_nf++; }
            if (Z[v] == 9) { n_nf++; n_fcl++; }
            if (Z[v] == 17) n_fcl++;
            if (g->adj_bo[p] == 3.0) has_tr = true;
            if (g->adj_bo[p] == 2.0) has_do = true;
        }
        if (Z[i] == 6) {
            if (n_o >= 2 && !is_carbonyl_c[i]) gem_poly_o += 1.0;
            if (n_n >= 2) gem_poly_n += 1.0;
            if (!is_sp2_c[i] && !in_ring[i] && deg[i] == 3) sp3_ch_br += 1.0;
            if (!is_sp2_c[i] && deg[i] == 4) sp3_quat_br += 1.0;
            if (n_fcl >= 2) cf_gem_cnt += 1.0;
            if (!in_ring[i] && !is_sp2_c[i] && deg[i] >= 2) sp3_bridge += 1.0;

            atype[i] = (is_carbonyl_c[i] || n_nf >= 2 || has_tr) ? 2 : (arom[i] ? 1 : 0);
            tcls[i]  = (is_carbonyl_c[i] || is_amidine_c[i] || has_tr) ? 2 : (arom[i] ? 1 : 0);
        } else if (Z[i] == 7) {
            atype[i] = (r_base[i] > 0.10 || (!arom[i] && !is_amide_n[i] && !is_nitro_n[i])) ? 3 : 4;
            bool adj_amid = false;
            for (int p = s; p < e; p++) if (is_amidine_c[g->adj_to[p]]) { adj_amid = true; break; }
            tcls[i] = (is_nitro_n[i] || is_amide_n[i] || (arom[i] && !adj_amid)) ? 4 : 3;
        } else if (Z[i] == 8) {
            int c8 = (deg[i] == 1 && (fc[i] == -1 || has_do)) ? 5 : 6;
            atype[i] = c8;
            tcls[i]  = c8;
        } else if (Z[i] == 9 || Z[i] == 16 || Z[i] == 17 || Z[i] == 35 || Z[i] == 53) {
            atype[i] = 7;
            tcls[i]  = 7;
        } else if (Z[i] == 15) {
            atype[i] = -1;
            tcls[i]  = 7;
        } else {
            atype[i] = -1;
            tcls[i]  = -1;
        }
    }

    /* 3-Atom Stereoelectronic Triplets (Family 8B) */
    for (int i = 0; i < n; i++) {
        int s = g->adj_off[i], e = g->adj_off[i + 1];
        if (is_amidine_c[i]) { if (in_ring[i]) tr_cyc_am += 1.0; else tr_acyc_am += 1.0; }
        if (tcls[i] == 3) {
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (Z[v] == 6) {
                    if (deg[v] >= 3) tr_ba_br += 1.0;
                    if (deg[v] == 4) tr_ba_qt += 1.0;
                }
            }
            if (in_ring[i] && !arom[i]) tr_al_rn += 1.0;
        }
        if (Z[i] == 6 && !arom[i]) {
            bool has_oh = false;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (Z[v] == 8 && nh[v] == 1 && deg[v] == 1) { has_oh = true; break; }
            }
            if (has_oh) {
                for (int p = s; p < e; p++) {
                    int v = g->adj_to[p];
                    if (Z[v] == 6) {
                        bool h_b = false, h_c = false;
                        for (int q = g->adj_off[v]; q < g->adj_off[v + 1]; q++) {
                            int w = g->adj_to[q];
                            if (tcls[w] == 3) h_b = true;
                            if (is_carbonyl_c[w]) h_c = true;
                        }
                        if (h_b) tr_hea += 1.0;
                        if (h_c) tr_stat += 1.0;
                    }
                }
            }
        }
        if (is_sulfonyl_s[i]) {
            for (int p = s; p < e; p++) if (Z[g->adj_to[p]] == 7) { tr_sulf += 1.0; break; }
        }
        if (is_amide_n[i]) {
            if (nh[i] >= 1) tr_sec_am += 1.0;
            else if (deg[i] >= 3) tr_tert_am += 1.0;
        }
        if (is_carbonyl_c[i]) {
            int nn = 0, no2 = 0;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (Z[v] == 7) nn++;
                if (Z[v] == 8 && deg[v] == 2) no2++;
            }
            if (nn >= 2 || (nn >= 1 && no2 >= 1)) tr_urea += 1.0;
        }
        if (Z[i] == 9 && s < e) {
            int nb = g->adj_to[s];
            int nf_nb = 0;
            for (int q = g->adj_off[nb]; q < g->adj_off[nb + 1]; q++) if (Z[g->adj_to[q]] == 9) nf_nb++;
            if (arom[nb] || nf_nb >= 2) tr_arf += 1.0;
        }
    }

    /* 4-Atom Connected Topological Torsions (Family 8A — O(m * deg^2) with O(1) LUT!) */
    double tt_cnt[32] = {0};
    for (int a = 0; a < n; a++) {
        int ca = tcls[a];
        if (ca < 0) continue;
        int sa = g->adj_off[a], ea = g->adj_off[a + 1];
        for (int pb = sa; pb < ea; pb++) {
            int b = g->adj_to[pb];
            if (b <= a) continue;
            int cb = tcls[b];
            if (cb < 0) continue;
            int sb = g->adj_off[b], eb = g->adj_off[b + 1];
            int mid = (ca << 6) | (cb << 3);
            for (int pu = sa; pu < ea; pu++) {
                int u = g->adj_to[pu];
                if (u == b) continue;
                int cu = tcls[u];
                if (cu < 0) continue;
                int key3 = (cu << 9) | mid;
                for (int pv = sb; pv < eb; pv++) {
                    int v = g->adj_to[pv];
                    if (v == a || v == u) continue;
                    int cv = tcls[v];
                    if (cv < 0) continue;
                    int8_t idx = g_qo_tbl.torsion_lut[key3 | cv];
                    if (idx >= 0) tt_cnt[idx] += 1.0;
                }
            }
        }
    }

    /* ---- 11. Continuous 1-Hop & 2-Hop GIN/WL Spectra + WL1_ATS Buffers + Chebyshev GFT ---- */
    /* Allocate 12*n doubles for H1_6[6][n] and H2_5[5][n] + F_gft scratch */
    double stack_wl[18 * QORIG_STACK_ATOMS];
    double* wlbuf = (n <= QORIG_STACK_ATOMS)
        ? stack_wl
        : (double*)malloc(18u * (size_t)n * sizeof(double));
    if (wlbuf) {
        double* h1_phi   = wlbuf +  0 * n;
        double* h1_q74   = wlbuf +  1 * n;
        double* h1_lp    = wlbuf +  2 * n;
        double* h1_hb    = wlbuf +  3 * n;
        double* h1_cr    = wlbuf +  4 * n;
        double* h1_ar    = wlbuf +  5 * n;
        double* h1_hbsgn = wlbuf +  6 * n;
        double* h2_arr[5] = {
            wlbuf + 7 * n, wlbuf + 8 * n, wlbuf + 9 * n, wlbuf + 10 * n, wlbuf + 11 * n
        };
        double* gft_c  = wlbuf + 12 * n;
        double* gft_p1 = wlbuf + 13 * n;
        double* gft_p2 = wlbuf + 14 * n;
        double* inv_sd = wlbuf + 15 * n;

        /* 1-hop GIN/WL aggregation */
        for (int i = 0; i < n; i++) {
            double sp = 0.0, sq = 0.0, sl = 0.0, sh = 0.0, sc = 0.0, sa = 0.0, shs = 0.0;
            for (int p = g->adj_off[i]; p < g->adj_off[i + 1]; p++) {
                int v = g->adj_to[p];
                sp  += phi_I[v];
                sq  += q74[v];
                sl  += logp_a[v];
                sh  += hb_tot[v];
                sc  += crowd[v];
                sa  += (double)arom[v];
                shs += (hba_eff[v] - hbd_eff[v]);
            }
            h1_phi[i]   = phi_I[i]  + 0.5 * sp;
            h1_q74[i]   = q74[i]    + 0.5 * sq;
            h1_lp[i]    = logp_a[i] + 0.5 * sl;
            h1_hb[i]    = hb_tot[i] + 0.5 * sh;
            h1_cr[i]    = crowd[i]  + 0.5 * sc;
            h1_ar[i]    = (double)arom[i] + 0.5 * sa;
            h1_hbsgn[i] = (hba_eff[i] - hbd_eff[i]) + 0.5 * shs;
            inv_sd[i]   = deg[i] > 0 ? 1.0 / sqrt((double)deg[i]) : 0.0;
        }

        /* 2-hop GIN/WL aggregation */
        const double* h1_5[5] = {h1_phi, h1_q74, h1_lp, h1_hbsgn, h1_cr};
        for (int i = 0; i < n; i++) {
            double s5[5] = {0};
            for (int p = g->adj_off[i]; p < g->adj_off[i + 1]; p++) {
                int v = g->adj_to[p];
                for (int c = 0; c < 5; c++) s5[c] += h1_5[c][v];
            }
            for (int c = 0; c < 5; c++) h2_arr[c][i] = h1_5[c][i] + 0.35 * s5[c];
        }

        for (int c = 0; c < 5; c++) {
            double sum = 0.0, mn = h2_arr[c][0], mx = h2_arr[c][0];
            for (int i = 0; i < n; i++) {
                double v = h2_arr[c][i];
                sum += v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            double mean = sum / (double)n, v2 = 0.0;
            for (int i = 0; i < n; i++) { double df = h2_arr[c][i] - mean; v2 += df * df; }
            int o = QO_WL2_PhiI_Mean + c * 4;
            values[o + 0].d = mean;
            values[o + 1].d = mx;
            values[o + 2].d = mn;
            values[o + 3].d = sqrt(v2 / (double)n);
        }
        {
            double mx_h = h1_hbsgn[0], mn_h = h1_hbsgn[0], mx_c = h1_cr[0], sc_sum = 0.0;
            for (int i = 0; i < n; i++) {
                if (h1_hbsgn[i] > mx_h) mx_h = h1_hbsgn[i];
                if (h1_hbsgn[i] < mn_h) mn_h = h1_hbsgn[i];
                if (h1_cr[i] > mx_c) mx_c = h1_cr[i];
                sc_sum += h1_cr[i];
            }
            double mc = sc_sum / (double)n, vc = 0.0;
            for (int i = 0; i < n; i++) { double df = h1_cr[i] - mc; vc += df * df; }
            values[QO_WL1_HBSign_Max].d = mx_h;
            values[QO_WL1_HBSign_Min].d = mn_h;
            values[QO_WL1_Crowd_Max].d  = mx_c;
            values[QO_WL1_Crowd_Std].d  = sqrt(vc / (double)n);
        }

        /* Exact Chebyshev Graph-Fourier Low/Mid/High Bands (Family 7C) */
        const double* gft_fields[6] = {phi_I, q74, logp_a, hb_tot, steric_acc, vdw_vol};
        for (int ch = 0; ch < 6; ch++) {
            const double* f = gft_fields[ch];
            double mean = 0.0;
            for (int i = 0; i < n; i++) mean += f[i];
            mean /= (double)n;
            double denom = 0.0;
            for (int i = 0; i < n; i++) {
                double fc_i = f[i] - mean;
                gft_c[i] = fc_i;
                denom += fc_i * fc_i;
            }
            int o = QO_GFT_Low_PhiI + ch * 3;
            if (denom > 1e-12) {
                for (int i = 0; i < n; i++) {
                    double acc = 0.0;
                    for (int p = g->adj_off[i]; p < g->adj_off[i + 1]; p++) {
                        int v = g->adj_to[p];
                        acc += inv_sd[v] * gft_c[v];
                    }
                    gft_p1[i] = inv_sd[i] * acc;
                }
                for (int i = 0; i < n; i++) {
                    double acc = 0.0;
                    for (int p = g->adj_off[i]; p < g->adj_off[i + 1]; p++) {
                        int v = g->adj_to[p];
                        acc += inv_sd[v] * gft_p1[v];
                    }
                    gft_p2[i] = inv_sd[i] * acc;
                }
                double el = 0.0, em = 0.0, eh = 0.0;
                for (int i = 0; i < n; i++) {
                    double xl = 0.25 * (gft_c[i] + 2.0 * gft_p1[i] + gft_p2[i]);
                    double xm = 0.50 * (gft_c[i] - gft_p2[i]);
                    double xh = 0.25 * (gft_c[i] - 2.0 * gft_p1[i] + gft_p2[i]);
                    el += xl * xl;
                    em += xm * xm;
                    eh += xh * xh;
                }
                values[o + 0].d = el / denom;
                values[o + 1].d = em / denom;
                values[o + 2].d = eh / denom;
            }
        }

        /* ---- 12. FUSED SINGLE UPPER-TRIANGLE PAIR PASS (NEON-friendly!) ----
         * Computes simultaneously:
         *  - GB-2D pair (neutral & pH-7.4)
         *  - 13-pair PhRDF bins & 3-pair CosmoRDF bins
         *  - HB_Overlap d2/d3/d4, IMHB 5/6/Ortho, FlexIMHB/RigidHB, Polyol, PeptideLinks, TS_HEA/Statine
         *  - ATS_PhiI/Q74/StericAcc/HB (d=1..6) & CrossLag_CrowdQ74/LogPHB (d=2,3,4,6)
         *  - WL1_ATS (6 channels x d=2..5)
         *  - SubPair (8x8x7), Ring2Ring (d=1..4), AmideArom (d=2..5), AromAliph (d=2..4)
         *  - VicDipCancel, BetaHetAmine, PolarPair_d2/3/4, VolShell/CrowdShell (d=2..8)
         */
        double gb_pair_n = 0.0, gb_pair_74 = 0.0;
        double ph_bins[QORIG_PH_MAX_D + 1][13];
        double cr_bins[QORIG_CR_MAX_D + 1][3];
        memset(ph_bins, 0, sizeof(ph_bins));
        memset(cr_bins, 0, sizeof(cr_bins));

        double hb_ov_d2 = 0.0, hb_ov_d3 = 0.0, hb_ov_d4 = 0.0;
        double imhb_5 = 0.0, imhb_6 = 0.0, imhb_ortho = 0.0, imhb_ortho_v2 = 0.0;
        double ats_phi[6] = {0}, ats_q74[6] = {0}, ats_acc[6] = {0}, ats_hb[6] = {0};
        double xc_cq[4] = {0}, xc_lh[4] = {0};
        double wl1_ats[6][4];
        memset(wl1_ats, 0, sizeof(wl1_ats));
        double sub_cnt[8][8][7];
        memset(sub_cnt, 0, sizeof(sub_cnt));
        double r2r[4] = {0}, am_ar[4] = {0}, ar_al[3] = {0};
        double vol_sh[7] = {0}, cr_sh[7] = {0};
        double vic_dip = 0.0, beta_het = 0.0, pol_d2 = 0.0, pol_d3 = 0.0, pol_d4 = 0.0;
        double polyol_vic = 0.0, ts_hea_sc = 0.0, ts_stat_sc = 0.0, pep_links = 0.0;

        /* Precompute compact per-atom masks for inner loop */
        uint8_t s_flags[QORIG_STACK_ATOMS];
        uint8_t* sf = (n <= QORIG_STACK_ATOMS) ? s_flags : (uint8_t*)calloc((size_t)n, 1);
        /* Bit flags: 0=hyd, 1=hal, 2=has_ring_nb, 3=amide_atom, 4=aliph_c, 5=oh_noncarb, 6=amide_c, 7=ewg_ofcl */
        if (sf) {
            for (int i = 0; i < n; i++) {
                uint8_t fl = 0;
                if ((Z[i] == 6 || Z[i] == 16 || Z[i] == 17 || Z[i] == 35 || Z[i] == 53) &&
                    fabs(q_tot[i]) < 0.14 && !is_carbonyl_c[i]) fl |= 1u << 0;
                if (Z[i] == 9 || Z[i] == 17 || Z[i] == 35 || Z[i] == 53) fl |= 1u << 1;
                for (int p = g->adj_off[i]; p < g->adj_off[i + 1]; p++) {
                    if (in_ring[g->adj_to[p]]) { fl |= 1u << 2; break; }
                }
                bool is_am_c = false;
                if (is_carbonyl_c[i]) {
                    for (int p = g->adj_off[i]; p < g->adj_off[i + 1]; p++) {
                        if (Z[g->adj_to[p]] == 7) { is_am_c = true; break; }
                    }
                }
                if (is_amide_n[i] || is_am_c) fl |= 1u << 3;
                if (Z[i] == 6 && !arom[i] && !is_carbonyl_c[i]) fl |= 1u << 4;
                if (Z[i] == 8 && nh[i] == 1 && deg[i] == 1 && g->adj_off[i] < g->adj_off[i + 1] &&
                    !is_carboxyl_c[g->adj_to[g->adj_off[i]]]) fl |= 1u << 5;
                if (is_am_c) fl |= 1u << 6;
                if (Z[i] == 8 || Z[i] == 9 || Z[i] == 17) fl |= 1u << 7;
                sf[i] = fl;
            }

            /* FlexIMHB & RigidHB per donor */
            double flex_imhb = 0.0, rigid_hb = 0.0;
            for (int i = 0; i < n; i++) {
                if (hbd_eff[i] <= 0.05) continue;
                bool hf = false, hr = false;
                const int16_t* di = dist + (size_t)i * (size_t)n;
                for (int j = 0; j < n; j++) {
                    if (j == i || hba_eff[j] <= 0.25) continue;
                    int d = di[j];
                    if (d == 3 || d == 4) {
                        if (!in_ring[i] && !in_ring[j]) {
                            if ((sf[i] & 4u) && (sf[j] & 4u)) hr = true;
                            else hf = true;
                        } else if (in_ring[i] != in_ring[j]) {
                            hf = true;
                        }
                    }
                }
                if (hf) flex_imhb += hbd_eff[i];
                if (hr) rigid_hb  += hbd_eff[i];
            }
            values[QO_FlexIMHB_Quench].d = flex_imhb;
            values[QO_RigidHB_Coop].d    = rigid_hb;

            /* Main single upper-triangle scan */
            for (int i = 0; i < n; i++) {
                const int16_t* di = dist + (size_t)i * (size_t)n;
                double qi = q_tot[i], q74i = q74[i], aq74i = fabs(q74i), rbi = r_born[i];
                double rbase_i = r_base[i], racid_i = r_acid[i];
                double hbdi = hbd_eff[i], hbai = hba_eff[i], hbi = hb_tot[i];
                double ar_i = (double)arom[i];
                double hyd_i = (sf[i] & 1u) ? 1.0 : 0.0;
                double hal_i = (sf[i] & 2u) ? 1.0 : 0.0;
                double spi = sig_pos_a[i], sni = sig_neg_a[i];
                double phii = phi_I[i], acci = steric_acc[i], cri = crowd[i], lpi = logp_a[i];
                double voli = vdw_vol[i] * (1.0 / 20.0);
                int rsys_i = ring_sys_id[i], ati = atype[i];
                uint8_t fli = sf[i];

                for (int j = i + 1; j < n; j++) {
                    int d = di[j];
                    if (d <= 0) continue;

                    /* GB-2D pair (neutral & pH-7.4) */
                    double rij = 1.42 * (double)d;
                    double r2 = rij * rij;
                    double rr = rbi * r_born[j];
                    double inv_fgb = 1.0 / sqrt(r2 + rr * exp(-r2 / (4.0 * rr)));
                    gb_pair_n  -= (qi   * q_tot[j]) * inv_fgb;
                    gb_pair_74 -= (q74i * q74[j])   * inv_fgb;

                    /* 13-pair PhRDF (d in 1..14) */
                    if (d <= QORIG_PH_MAX_D) {
                        double rb_j = r_base[j], ra_j = r_acid[j];
                        double hbd_j = hbd_eff[j], hba_j = hba_eff[j];
                        double ar_j = (double)arom[j];
                        double hyd_j = (sf[j] & 1u) ? 1.0 : 0.0;
                        double hal_j = (sf[j] & 2u) ? 1.0 : 0.0;
                        double* pb = ph_bins[d];
                        pb[0]  += rbase_i * hyd_j + hyd_i * rb_j;
                        pb[1]  += hbdi    * hba_j + hbai  * hbd_j;
                        pb[2]  += hbdi    * ar_j  + ar_i  * hbd_j;
                        pb[3]  += ar_i    * ar_j;
                        pb[4]  += hbai    * hyd_j + hyd_i * hba_j;
                        pb[5]  += rbase_i * hbd_j + hbdi  * rb_j;
                        pb[6]  += rbase_i * ar_j  + ar_i  * rb_j;
                        pb[7]  += hal_i   * ar_j  + ar_i  * hal_j;
                        pb[8]  += hbdi    * hbd_j;
                        pb[9]  += hbai    * hba_j;
                        pb[10] += rbase_i * hba_j + hbai  * rb_j;
                        pb[11] += racid_i * rb_j  + rbase_i * ra_j;
                        pb[12] += racid_i * hyd_j + hyd_i * ra_j;
                    }

                    /* 3-pair CosmoRDF (d in 1..12) */
                    if (d <= QORIG_CR_MAX_D) {
                        double spj = sig_pos_a[j], snj = sig_neg_a[j];
                        cr_bins[d][0] += spi * snj + sni * spj;
                        cr_bins[d][1] += sni * snj;
                        cr_bins[d][2] += spi * spj;
                    }

                    /* Normalized VolShell & CrowdShell (d in 2..8) */
                    if (d >= 2 && d <= 8) {
                        vol_sh[d - 2] += voli * (vdw_vol[j] * (1.0 / 20.0));
                        cr_sh[d - 2]  += cri  * crowd[j];
                    }

                    /* Exact integer lags d in 1..6 */
                    if (d <= 6) {
                        int d1 = d - 1;
                        ats_phi[d1] += phii * phi_I[j];
                        ats_q74[d1] += q74i * q74[j];
                        ats_acc[d1] += acci * steric_acc[j];
                        ats_hb[d1]  += hbi  * hb_tot[j];

                        if (d == 2 || d == 3 || d == 4 || d == 6) {
                            int xl = (d == 6) ? 3 : (d - 2);
                            xc_cq[xl] += cri * fabs(q74[j]) + aq74i * crowd[j];
                            xc_lh[xl] += lpi * hb_tot[j] + hbi * logp_a[j];
                        }

                        if (d >= 2 && d <= 5) {
                            int wl = d - 2;
                            wl1_ats[0][wl] += h1_phi[i] * h1_phi[j];
                            wl1_ats[1][wl] += h1_q74[i] * h1_q74[j];
                            wl1_ats[2][wl] += h1_lp[i]  * h1_lp[j];
                            wl1_ats[3][wl] += h1_hb[i]  * h1_hb[j];
                            wl1_ats[4][wl] += h1_cr[i]  * h1_cr[j];
                            wl1_ats[5][wl] += h1_ar[i]  * h1_ar[j];

                            if (((fli & 8u) && arom[j]) || (arom[i] && (sf[j] & 8u)))
                                am_ar[wl] += 1.0;
                        }

                        int atj = atype[j];
                        if (ati >= 0 && atj >= 0) {
                            int lo = ati < atj ? ati : atj;
                            int hi = ati < atj ? atj : ati;
                            sub_cnt[lo][hi][d] += 0.5 * (acci + steric_acc[j]);
                        }

                        if (d <= 4) {
                            if (rsys_i >= 0 && ring_sys_id[j] >= 0 && rsys_i != ring_sys_id[j])
                                r2r[d - 1] += 1.0;
                            if (d >= 2 && ((arom[i] && (sf[j] & 16u)) || ((fli & 16u) && arom[j])))
                                ar_al[d - 2] += 1.0;

                            if (hbi > 0.05 && hb_tot[j] > 0.05) {
                                double hp = hbi * hb_tot[j];
                                if (d == 2) hb_ov_d2 += hp;
                                else if (d == 3) {
                                    hb_ov_d3 += hp;
                                    imhb_5 += hbdi * hba_eff[j] + hbai * hbd_eff[j];
                                } else if (d == 4) {
                                    hb_ov_d4 += hp;
                                    double phb = hbdi * hba_eff[j] + hbai * hbd_eff[j];
                                    imhb_6 += phb;
                                    if ((fli & 4u) && (sf[j] & 4u)) {
                                        imhb_ortho += phb;
                                        if (hbdi > 0.05 && hba_eff[j] > 0.25)
                                            imhb_ortho_v2 += hbdi * (hba_eff[j] < 1.5 ? hba_eff[j] : 1.5);
                                        if (hbd_eff[j] > 0.05 && hbai > 0.25)
                                            imhb_ortho_v2 += hbd_eff[j] * (hbai < 1.5 ? hbai : 1.5);
                                    }
                                }
                            }

                            if ((Z[i] == 7 || Z[i] == 8) && (Z[j] == 7 || Z[j] == 8)) {
                                if (d == 2) pol_d2 += 1.0;
                                else if (d == 3) pol_d3 += 1.0;
                                else if (d == 4) pol_d4 += 1.0;
                            }

                            if ((fli & 128u) && (sf[j] & 128u)) {
                                if (d == 2) vic_dip += sig_atom[i] * sig_atom[j];
                                else if (d == 3) vic_dip += 0.4 * sig_atom[i] * sig_atom[j];
                            }

                            if (d == 3) {
                                if ((fli & 32u) && (sf[j] & 32u)) polyol_vic += 1.0;
                                if ((fli & 32u) && r_base[j] > 0.1) ts_hea_sc += r_base[j] * steric_acc[j];
                                if ((sf[j] & 32u) && rbase_i > 0.1) ts_hea_sc += rbase_i * acci;
                                if ((fli & 32u) && (sf[j] & 64u)) ts_stat_sc += 1.0;
                                if ((sf[j] & 32u) && (fli & 64u)) ts_stat_sc += 1.0;
                                if (rbase_i > 0.15 && (Z[j] == 7 || Z[j] == 8 || Z[j] == 9 || is_carbonyl_c[j]))
                                    beta_het += rbase_i * (sig_atom[j] > 0.2 ? sig_atom[j] : 0.2);
                                if (r_base[j] > 0.15 && (Z[i] == 7 || Z[i] == 8 || Z[i] == 9 || is_carbonyl_c[i]))
                                    beta_het += r_base[j] * (sig_atom[i] > 0.2 ? sig_atom[i] : 0.2);
                            }
                            if ((d == 3 || d == 4) && (fli & 64u) && (sf[j] & 64u)) {
                                pep_links += 1.0;
                            }
                        }
                    }
                }
            }

            if (sf != s_flags) free(sf);
        }

        /* Contract PhRDF (13 x 4 = 52) & CosmoRDF (3 x 3 = 9) */
        for (int pair = 0; pair < 13; pair++) {
            for (int r = 0; r < 4; r++) {
                double acc = 0.0;
                for (int d = 1; d <= QORIG_PH_MAX_D; d++) acc += g_qo_tbl.k_ph[d][r] * ph_bins[d][pair];
                values[QO_PhRDF_BaseHyd_20 + pair * 4 + r].d = acc;
            }
        }
        for (int pair = 0; pair < 3; pair++) {
            for (int r = 0; r < 3; r++) {
                double acc = 0.0;
                for (int d = 1; d <= QORIG_CR_MAX_D; d++) acc += g_qo_tbl.k_cr[d][r] * cr_bins[d][pair];
                values[QO_CosmoRDF_PosNeg_20 + pair * 3 + r].d = acc;
            }
        }

        /* Store GB-2D, Solv2D, LSER, ATS, CrossLag, WL1_ATS, SubPair, Motifs, Vol/Crowd Shells */
        double gb_tot_n  = gb_self_n  + gb_pair_n;
        double gb_tot_74 = gb_self_74 + gb_pair_74;
        double hbd_ext = hbd_sum - 0.45 * values[QO_FlexIMHB_Quench].d;
        if (hbd_ext < 0.0) hbd_ext = 0.0;
        double hbd_v2 = hbd_sum + lser_a_polch;
        double solv_est = 14.0 * gb_tot_n - 2.6 * hba_sum - 3.8 * hbd_ext - 0.9 * values[QO_RigidHB_Coop].d
                        - 1.5 * arom_lac_pol - 0.8 * quinone_pol + 0.06 * polz_sum;
        double solv_est_74 = 14.0 * gb_tot_74 - 2.6 * hba_sum - 3.8 * hbd_sum + 0.06 * polz_sum;
        double lser_hyd = 0.80 * mcgowan_v - 1.70 * sqrt(bond_dip_sq + 1e-12)
                        - 3.60 * hbd_v2 - 4.20 * hba_sum + 1.10 * sqrt(imhb_ortho_v2) - 1.40 * arom_lac_pol;

        values[QO_GB2D_Self].d        = gb_self_n;
        values[QO_GB2D_SelfPi].d      = gb_self_pi;
        values[QO_GB2D_Pair].d        = gb_pair_n;
        values[QO_GB2D_Total].d       = gb_tot_n;
        values[QO_Solv2D_Est].d       = solv_est;
        values[QO_HBD_ExtSum].d       = hbd_ext;
        values[QO_LSER_HydEst].d      = lser_hyd;
        values[QO_PolyolOxide_Score].d = polyol_vic + 0.5 * (double)dipolar_ox;

        values[QO_GB2D_pH74_Self].d   = gb_self_74;
        values[QO_GB2D_pH74_Pair].d   = gb_pair_74;
        values[QO_GB2D_pH74_Total].d  = gb_tot_74;
        values[QO_GB2D_IonDelta].d    = gb_tot_74 - gb_tot_n;
        values[QO_Solv2D_Est_pH74].d  = solv_est_74;

        values[QO_HB_Overlap_d2].d    = hb_ov_d2;
        values[QO_HB_Overlap_d3].d    = hb_ov_d3;
        values[QO_HB_Overlap_d4].d    = hb_ov_d4;
        values[QO_IMHB_5Ring].d       = imhb_5;
        values[QO_IMHB_6Ring].d       = imhb_6;
        values[QO_IMHB_AromOrtho].d   = imhb_ortho;

        for (int d = 0; d < 6; d++) {
            values[QO_ATS_PhiI_1 + d].d      = ats_phi[d];
            values[QO_ATS_Q74_1 + d].d       = ats_q74[d];
            values[QO_ATS_StericAcc_1 + d].d = ats_acc[d];
            values[QO_ATS_HB_1 + d].d        = ats_hb[d];
        }
        for (int k = 0; k < 4; k++) {
            values[QO_CrossLag_CrowdQ74_2 + k].d = xc_cq[k];
            values[QO_CrossLag_LogPHB_2 + k].d   = xc_lh[k];
            values[QO_Motif_Ring2Ring_d1 + k].d  = r2r[k];
            values[QO_Motif_AmideArom_d2 + k].d  = am_ar[k];
        }
        for (int k = 0; k < 3; k++) values[QO_Motif_AromAliph_d2 + k].d = ar_al[k];
        for (int c = 0; c < 6; c++) {
            for (int l = 0; l < 4; l++) values[QO_WL1_ATS_PhiI_d2 + c * 4 + l].d = wl1_ats[c][l];
        }
        for (int k = 0; k < 24; k++) {
            int a = k_sub_pairs[k][0], b = k_sub_pairs[k][1], lag = k_sub_pairs[k][2];
            int lo = a < b ? a : b, hi = a < b ? b : a;
            values[QO_SubPair_T0T0_d3 + k].d = sub_cnt[lo][hi][lag];
        }
        double inv_n = 1.0 / (double)n;
        for (int k = 0; k < 7; k++) {
            values[QO_VolShell_Norm_d2 + k].d   = vol_sh[k] * inv_n;
            values[QO_CrowdShell_Norm_d2 + k].d = cr_sh[k]  * inv_n;
        }
        values[QO_Motif_VicDipCancel].d = vic_dip;
        values[QO_Motif_BetaHetAmine].d = beta_het;
        values[QO_TS_HEA_Score].d       = ts_hea_sc;
        values[QO_TS_Statine_Score].d   = ts_stat_sc;
        values[QO_PeptideLink_Count].d  = pep_links;
        values[QO_PolarPair_d2].d       = pol_d2;
        values[QO_PolarPair_d3].d       = pol_d3;
        values[QO_PolarPair_d4].d       = pol_d4;

        if (wlbuf != stack_wl) free(wlbuf);
    }

    /* ---- 13. 3-Point Pharmacophore Triangle Spectra (TriRDF, 21) & Extrema Distances (10) ---- */
    {
        int s_i[5 * QORIG_STACK_ATOMS];
        double s_w[5 * QORIG_STACK_ATOMS];
        int* ti = (n <= QORIG_STACK_ATOMS) ? s_i : (int*)malloc(5u * (size_t)n * sizeof(int));
        double* tw = (n <= QORIG_STACK_ATOMS) ? s_w : (double*)malloc(5u * (size_t)n * sizeof(double));
        if (ti && tw) {
            int* i_base = ti + 0 * n; double* w_base = tw + 0 * n; int nb_c = 0;
            int* i_hbd  = ti + 1 * n; double* w_hbd  = tw + 1 * n; int nd_c = 0;
            int* i_hba  = ti + 2 * n; double* w_hba  = tw + 2 * n; int na_c = 0;
            int* i_arom = ti + 3 * n; double* w_arom = tw + 3 * n; int nr_c = 0;
            int* i_hyd  = ti + 4 * n; double* w_hyd  = tw + 4 * n; int nhy_c = 0;
            for (int i = 0; i < n; i++) {
                if (r_base[i] > 0.05)  { i_base[nb_c] = i; w_base[nb_c++] = r_base[i]; }
                if (hbd_eff[i] > 0.05) { i_hbd[nd_c]  = i; w_hbd[nd_c++]  = hbd_eff[i]; }
                if (hba_eff[i] > 0.15) { i_hba[na_c]  = i; w_hba[na_c++]  = hba_eff[i]; }
                if (arom[i])           { i_arom[nr_c] = i; w_arom[nr_c++] = 1.0; }
                if ((Z[i] == 6 || Z[i] == 16 || Z[i] == 17 || Z[i] == 35 || Z[i] == 53) &&
                    fabs(q_tot[i]) < 0.14 && !is_carbonyl_c[i]) {
                    i_hyd[nhy_c] = i; w_hyd[nhy_c++] = 1.0;
                }
            }
            /* Cap triangle enumeration on huge polymeric graphs (n > 128) */
            if (n <= 128) {
                double out3[3];
                qo_tri_stats(i_base, w_base, nb_c, i_hbd, w_hbd, nd_c, i_arom, w_arom, nr_c, dist, n, false, out3);
                for (int k = 0; k < 3; k++) values[QO_Tri_BaseHBDArom_Sum + k].d = out3[k];
                qo_tri_stats(i_base, w_base, nb_c, i_hba, w_hba, na_c, i_hyd, w_hyd, nhy_c, dist, n, false, out3);
                for (int k = 0; k < 3; k++) values[QO_Tri_BaseHBAHyd_Sum + k].d = out3[k];
                qo_tri_stats(i_hbd, w_hbd, nd_c, i_hba, w_hba, na_c, i_arom, w_arom, nr_c, dist, n, false, out3);
                for (int k = 0; k < 3; k++) values[QO_Tri_HBDHBAArom_Sum + k].d = out3[k];
                qo_tri_stats(i_hbd, w_hbd, nd_c, i_hba, w_hba, na_c, i_hyd, w_hyd, nhy_c, dist, n, false, out3);
                for (int k = 0; k < 3; k++) values[QO_Tri_HBDHBAHyd_Sum + k].d = out3[k];
                qo_tri_stats(i_arom, w_arom, nr_c, i_arom, w_arom, nr_c, i_base, w_base, nb_c, dist, n, true, out3);
                for (int k = 0; k < 3; k++) values[QO_Tri_AromAromBase_Sum + k].d = out3[k];
                qo_tri_stats(i_arom, w_arom, nr_c, i_arom, w_arom, nr_c, i_hbd, w_hbd, nd_c, dist, n, true, out3);
                for (int k = 0; k < 3; k++) values[QO_Tri_AromAromHBD_Sum + k].d = out3[k];
                qo_tri_stats(i_hba, w_hba, na_c, i_hba, w_hba, na_c, i_arom, w_arom, nr_c, dist, n, true, out3);
                for (int k = 0; k < 3; k++) values[QO_Tri_HBAHBA_Arom_Sum + k].d = out3[k];
            }

            /* Pharmacophore Extrema Distances (strictly using thresholds >0.10, >0.08, >0.20) */
            int nb2 = 0, nd2 = 0, na2 = 0;
            for (int i = 0; i < n; i++) {
                if (r_base[i] > 0.10)  i_base[nb2++] = i;
                if (hbd_eff[i] > 0.08) i_hbd[nd2++]  = i;
                if (hba_eff[i] > 0.20) i_hba[na2++]  = i;
            }
            qo_pair_minmaxmean(i_base, nb2, i_arom, nr_c, dist, n, false,
                               &values[QO_PhDist_BaseArom_Min].d,
                               &values[QO_PhDist_BaseArom_Max].d,
                               &values[QO_PhDist_BaseArom_Mean].d);
            qo_pair_minmaxmean(i_base, nb2, i_hbd, nd2, dist, n, false,
                               &values[QO_PhDist_BaseHBD_Min].d, NULL,
                               &values[QO_PhDist_BaseHBD_Mean].d);
            qo_pair_minmaxmean(i_base, nb2, i_hba, na2, dist, n, false,
                               &values[QO_PhDist_BaseHBA_Min].d, NULL,
                               &values[QO_PhDist_BaseHBA_Mean].d);
            qo_pair_minmaxmean(i_hbd, nd2, i_hba, na2, dist, n, false,
                               &values[QO_PhDist_HBDHBA_Min].d,
                               &values[QO_PhDist_HBDHBA_Max].d, NULL);
            qo_pair_minmaxmean(i_arom, nr_c, i_arom, nr_c, dist, n, true,
                               NULL, &values[QO_PhDist_AromArom_Max].d, NULL);
        }
        if (ti && ti != s_i) free(ti);
        if (tw && tw != s_w) free(tw);
    }

    /* ---- 14. Spectral Block on Largest Connected Component:
     *          MDS-2D (11) + Multipoles (5) + USRCAT-2D (32) + Effective Resistance (5) ---- */
    if (n >= 3) {
        /* Find largest connected component from fast_graph_t */
        int best_c = 0, nc = 0;
        for (int c = 0; c < g->num_comps; c++) {
            int sz = g->comp_off[c + 1] - g->comp_off[c];
            if (sz > nc) { nc = sz; best_c = c; }
        }
        if (nc >= 3 && nc <= QORIG_MAX_SPECTRAL) {
            const int* cidx = g->comp_nodes + g->comp_off[best_c];
            size_t n2s = (size_t)nc * (size_t)nc;
            double stack_mat[64 * 64 + 12 * 64];
            double* mbuf = (nc <= 64)
                ? stack_mat
                : (double*)malloc((n2s + 12u * (size_t)nc) * sizeof(double));
            if (mbuf) {
                double* mat   = mbuf;
                double* evals = mbuf + n2s;
                double* ework = evals + nc;
                double* rmean = ework + nc;
                double* d_ctd = rmean + nc;
                double* d_cst = d_ctd + nc;
                double* d_fct = d_cst + nc;
                double* d_ftf = d_fct + nc;
                double* x_c0  = d_ftf + nc;
                double* x_c1  = x_c0  + nc;
                double* x_c2  = x_c1  + nc;
                double* w_sub = x_c2  + nc;

                /* 14A. Classical MDS Gram matrix G = -0.5 * J * D^2 * J */
                double grand = 0.0;
                for (int i = 0; i < nc; i++) {
                    const int16_t* di = dist + (size_t)cidx[i] * (size_t)n;
                    double rs = 0.0;
                    for (int j = 0; j < nc; j++) {
                        double dij = (double)di[cidx[j]];
                        double d2 = dij * dij;
                        mat[(size_t)i * (size_t)nc + (size_t)j] = d2;
                        rs += d2;
                    }
                    rmean[i] = rs / (double)nc;
                    grand += rmean[i];
                }
                grand /= (double)nc;
                for (int i = 0; i < nc; i++) {
                    double ri_m = rmean[i];
                    double* row = mat + (size_t)i * (size_t)nc;
                    for (int j = 0; j < nc; j++) {
                        row[j] = -0.5 * (row[j] - ri_m - rmean[j] + grand);
                    }
                }

                if (fast_symmetric_eigenvectors(mat, nc, evals, ework)) {
                    double tr_pos = 0.0;
                    for (int k = 0; k < nc; k++) if (evals[k] > 0.0) tr_pos += evals[k];
                    double l1 = evals[nc - 1] > 0.0 ? evals[nc - 1] : 0.0;
                    double l2 = evals[nc - 2] > 0.0 ? evals[nc - 2] : 0.0;
                    double l3 = evals[nc - 3] > 0.0 ? evals[nc - 3] : 0.0;
                    double l4 = (nc >= 4 && evals[nc - 4] > 0.0) ? evals[nc - 4] : 0.0;

                    values[QO_MDS2D_Rg].d = tr_pos > 0.0 ? sqrt(tr_pos / (double)nc) : 0.0;
                    values[QO_MDS2D_L1].d = sqrt(l1 / (double)nc);
                    values[QO_MDS2D_L2].d = sqrt(l2 / (double)nc);
                    values[QO_MDS2D_L3].d = sqrt(l3 / (double)nc);

                    if (l1 > 1e-12) {
                        values[QO_MDS2D_NPR1].d = l2 / l1;
                        values[QO_MDS2D_NPR2].d = l3 / l1;
                        double st = l1 + l2 + l3;
                        values[QO_MDS2D_Asphericity].d = st > 1e-12
                            ? ((l1 - l2) * (l1 - l2) + (l2 - l3) * (l2 - l3) + (l1 - l3) * (l1 - l3)) / (2.0 * st * st)
                            : 0.0;

                        /* 1D principal axis projections (guard l1 == l2 exact degeneracy for permutation invariance!) */
                        bool u1_unique = (l1 - l2) > 1e-6 * (l1 + 1e-12);
                        double s1 = sqrt(l1);
                        double max_u1 = 0.0, x1sq_mean = 0.0;
                        for (int i = 0; i < nc; i++) {
                            double u1i = mat[(size_t)i * (size_t)nc + (size_t)(nc - 1)];
                            double au = fabs(u1i);
                            if (au > max_u1) max_u1 = au;
                            double xi = u1i * s1;
                            x_c0[i] = xi;
                            x1sq_mean += xi * xi;
                        }
                        x1sq_mean /= (double)nc;

                        /* Base eccentricity centrality (purely distance-based, always invariant!) */
                        if (max_rbase > 0.05) {
                            double max_ecc = 0.0;
                            for (int i = 0; i < nc; i++) {
                                const int16_t* di = dist + (size_t)cidx[i] * (size_t)n;
                                double ecc = 0.0;
                                for (int j = 0; j < nc; j++) {
                                    double dij = (double)di[cidx[j]];
                                    if (dij > ecc) ecc = dij;
                                }
                                ework[i] = ecc;
                                if (ecc > max_ecc) max_ecc = ecc;
                            }
                            double bc_sum = 0.0, bpos_sum = 0.0, basp_sum = 0.0;
                            int bc_cnt = 0;
                            for (int i = 0; i < nc; i++) {
                                if (r_base[cidx[i]] >= max_rbase - 1e-9) {
                                    if (max_ecc > 0.0) bc_sum += ework[i] / max_ecc;
                                    if (u1_unique && max_u1 > 1e-12) {
                                        bpos_sum += fabs(mat[(size_t)i * (size_t)nc + (size_t)(nc - 1)]) / max_u1;
                                        double mx_sp = 0.0;
                                        for (int j = 0; j < nc; j++) {
                                            if (arom[cidx[j]]) {
                                                double sp = fabs(x_c0[j] - x_c0[i]);
                                                if (sp > mx_sp) mx_sp = sp;
                                            }
                                        }
                                        basp_sum += mx_sp;
                                    }
                                    bc_cnt++;
                                }
                            }
                            if (bc_cnt > 0) {
                                values[QO_MDS2D_BaseCentFrac].d = bc_sum / (double)bc_cnt;
                                if (u1_unique) {
                                    values[QO_MDS2D_BaseAxisPos].d = bpos_sum / (double)bc_cnt;
                                    values[QO_MDS_BaseAromSpan].d  = basp_sum / (double)bc_cnt;
                                }
                            }
                        }

                        if (u1_unique) {
                            double hb_num = 0.0, hb_den = 0.0;
                            double lp_dip = 0.0, q74_dip = 0.0, pol_q = 0.0, lp_q = 0.0;
                            double ar_min = 1e9, ar_max = -1e9;
                            bool has_ar = false;
                            for (int i = 0; i < nc; i++) {
                                int gi = cidx[i];
                                double u1i = mat[(size_t)i * (size_t)nc + (size_t)(nc - 1)];
                                double xi = x_c0[i];
                                double x2c = xi * xi - x1sq_mean;
                                hb_num += hb_tot[gi] * u1i;
                                hb_den += hb_tot[gi];
                                lp_dip += logp_a[gi] * xi;
                                q74_dip += q74[gi] * xi;
                                pol_q += hb_tot[gi] * x2c;
                                lp_q += logp_a[gi] * x2c;
                                if (arom[gi]) {
                                    has_ar = true;
                                    if (xi < ar_min) ar_min = xi;
                                    if (xi > ar_max) ar_max = xi;
                                }
                            }
                            if (hb_den > 1e-9 && max_u1 > 1e-12)
                                values[QO_MDS2D_HBAxisOffset].d = fabs(hb_num) / (hb_den * max_u1);
                            if (has_ar) values[QO_MDS2D_AromAxisSpan].d = ar_max - ar_min;
                            values[QO_MDS_LogP_Dipole].d     = fabs(lp_dip);
                            values[QO_MDS_Charge74_Dipole].d = fabs(q74_dip);
                            values[QO_MDS_Polar_Quad].d      = pol_q;
                            values[QO_MDS_LogP_Quad].d       = lp_q;
                        }

                        /* 14B. USRCAT-2D on Top-3 Non-Degenerate Intrinsic MDS Subspace */
                        int kdim = 3;
                        if (nc > 3 && l3 > 1e-9 && (l3 - l4) <= 1e-6 * (l1 + 1e-12)) {
                            kdim = ((l2 - l3) > 1e-6 * (l1 + 1e-12)) ? 2 : (u1_unique ? 1 : 0);
                        }
                        double s2 = (kdim >= 2 && l2 > 1e-12) ? sqrt(l2) : 0.0;
                        double s3 = (kdim >= 3 && l3 > 1e-12) ? sqrt(l3) : 0.0;
                        if (kdim == 0) s1 = 0.0;

                        double min_dc = 1e9, max_dc = 0.0;
                        for (int i = 0; i < nc; i++) {
                            x_c0[i] = s1 * mat[(size_t)i * (size_t)nc + (size_t)(nc - 1)];
                            x_c1[i] = s2 * mat[(size_t)i * (size_t)nc + (size_t)(nc - 2)];
                            x_c2[i] = s3 * mat[(size_t)i * (size_t)nc + (size_t)(nc - 3)];
                            double dc = sqrt(x_c0[i] * x_c0[i] + x_c1[i] * x_c1[i] + x_c2[i] * x_c2[i]);
                            d_ctd[i] = dc;
                            if (dc < min_dc) min_dc = dc;
                            if (dc > max_dc) max_dc = dc;
                        }
                        double tol = 1e-7 * (max_dc + 1.0);
                        double cst[3] = {0}, fct[3] = {0}, ftf[3] = {0};
                        int n_cst = 0, n_fct = 0, n_ftf = 0;
                        for (int i = 0; i < nc; i++) {
                            if (d_ctd[i] <= min_dc + tol) {
                                cst[0] += x_c0[i]; cst[1] += x_c1[i]; cst[2] += x_c2[i]; n_cst++;
                            }
                            if (d_ctd[i] >= max_dc - tol) {
                                fct[0] += x_c0[i]; fct[1] += x_c1[i]; fct[2] += x_c2[i]; n_fct++;
                            }
                        }
                        if (n_cst > 0) { cst[0] /= n_cst; cst[1] /= n_cst; cst[2] /= n_cst; }
                        if (n_fct > 0) { fct[0] /= n_fct; fct[1] /= n_fct; fct[2] /= n_fct; }

                        double max_df = 0.0;
                        for (int i = 0; i < nc; i++) {
                            double a0 = x_c0[i] - cst[0], a1 = x_c1[i] - cst[1], a2 = x_c2[i] - cst[2];
                            d_cst[i] = sqrt(a0 * a0 + a1 * a1 + a2 * a2);
                            double b0 = x_c0[i] - fct[0], b1 = x_c1[i] - fct[1], b2 = x_c2[i] - fct[2];
                            d_fct[i] = sqrt(b0 * b0 + b1 * b1 + b2 * b2);
                            if (d_fct[i] > max_df) max_df = d_fct[i];
                        }
                        double tolf = 1e-7 * (max_df + 1.0);
                        for (int i = 0; i < nc; i++) {
                            if (d_fct[i] >= max_df - tolf) {
                                ftf[0] += x_c0[i]; ftf[1] += x_c1[i]; ftf[2] += x_c2[i]; n_ftf++;
                            }
                        }
                        if (n_ftf > 0) { ftf[0] /= n_ftf; ftf[1] /= n_ftf; ftf[2] /= n_ftf; }
                        for (int i = 0; i < nc; i++) {
                            double c0 = x_c0[i] - ftf[0], c1 = x_c1[i] - ftf[1], c2 = x_c2[i] - ftf[2];
                            d_ftf[i] = sqrt(c0 * c0 + c1 * c1 + c2 * c2);
                        }

                        double m3[3];
                        qo_moments3(d_ctd, nc, m3);
                        values[QO_USRCAT2D_CTD_Mean].d = m3[0]; values[QO_USRCAT2D_CTD_Std].d = m3[1]; values[QO_USRCAT2D_CTD_Skew].d = m3[2];
                        qo_moments3(d_cst, nc, m3);
                        values[QO_USRCAT2D_CST_Mean].d = m3[0]; values[QO_USRCAT2D_CST_Std].d = m3[1]; values[QO_USRCAT2D_CST_Skew].d = m3[2];
                        qo_moments3(d_fct, nc, m3);
                        values[QO_USRCAT2D_FCT_Mean].d = m3[0]; values[QO_USRCAT2D_FCT_Std].d = m3[1]; values[QO_USRCAT2D_FCT_Skew].d = m3[2];
                        qo_moments3(d_ftf, nc, m3);
                        values[QO_USRCAT2D_FTF_Mean].d = m3[0]; values[QO_USRCAT2D_FTF_Std].d = m3[1]; values[QO_USRCAT2D_FTF_Skew].d = m3[2];

                        /* 5 pharmacophore subsets x {CTD, FCT} x {Mean, Std} */
                        for (int sub = 0; sub < 5; sub++) {
                            for (int i = 0; i < nc; i++) {
                                int gi = cidx[i];
                                double wi = 0.0;
                                if (sub == 0) {
                                    bool has_no = false;
                                    for (int p = g->adj_off[gi]; p < g->adj_off[gi + 1]; p++) {
                                        int zv = Z[g->adj_to[p]];
                                        if (zv == 7 || zv == 8) { has_no = true; break; }
                                    }
                                    if ((Z[gi] == 6 || Z[gi] == 16 || Z[gi] == 17 || Z[gi] == 35 || Z[gi] == 53) &&
                                        !is_carbonyl_c[gi] && !is_amidine_c[gi] && !has_no) wi = 1.0;
                                } else if (sub == 1) {
                                    wi = (double)arom[gi];
                                } else if (sub == 2) {
                                    wi = ((Z[gi] == 7 || Z[gi] == 8) && nh[gi] >= 1) ? (double)nh[gi] : 0.0;
                                } else if (sub == 3) {
                                    wi = (Z[gi] == 8 || (Z[gi] == 7 && !is_amide_n[gi] && !is_nitro_n[gi] && fc[gi] <= 0)) ? 1.0 : 0.0;
                                } else {
                                    bool hno = false;
                                    for (int p = g->adj_off[gi]; p < g->adj_off[gi + 1]; p++)
                                        if (Z[g->adj_to[p]] == 8 && fc[g->adj_to[p]] < 0) { hno = true; break; }
                                    if (Z[gi] == 7 && ((fc[gi] > 0 && !hno) ||
                                        (fc[gi] == 0 && !is_amide_n[gi] && !is_nitro_n[gi] && !is_nitrile_n[gi] &&
                                         (!arom[gi] || (nh[gi] == 0 && deg[gi] == 2))))) wi = 1.0;
                                }
                                w_sub[i] = wi;
                            }
                            double mc[2], mf[2];
                            qo_moments2_w(d_ctd, w_sub, nc, mc);
                            qo_moments2_w(d_fct, w_sub, nc, mf);
                            int o = QO_USRCAT2D_Hyd_CTD_Mean + sub * 4;
                            values[o + 0].d = mc[0]; values[o + 1].d = mc[1];
                            values[o + 2].d = mf[0]; values[o + 3].d = mf[1];
                        }
                    }
                }

                /* 14C. Exact Graph-Laplacian Effective Resistance via NEON Cholesky on M = L + (1/nc)11^T!
                 * Since M = L_c L_c^T, Y = L_c^{-1} => M^{-1} = Y^T Y, R_ij = ||y_i - y_j||^2! */
                double inv_nc = 1.0 / (double)nc;
                for (int i = 0; i < nc; i++) {
                    const int16_t* di = dist + (size_t)cidx[i] * (size_t)n;
                    double* row = mat + (size_t)i * (size_t)nc;
                    double deg_c = 0.0;
                    for (int j = 0; j < nc; j++) {
                        if (i != j && di[cidx[j]] == 1) {
                            row[j] = inv_nc - 1.0;
                            deg_c += 1.0;
                        } else {
                            row[j] = inv_nc;
                        }
                    }
                    row[i] = deg_c + inv_nc;
                }

                if (fast_cholesky_factor(mat, nc)) {
                    /* Invert lower-triangular L_c in place into Y (stored in lower triangle of mat? No, need scratch!)
                     * Compute M^{-1} column-by-column or invert lower-triangular L_c into a small scratch:
                     * Actually, inverting L_c IN-PLACE in the lower triangle is standard and O(nc^3/6) with ZERO extra RAM! */
                    for (int i = 0; i < nc; i++) {
                        double inv_d = 1.0 / mat[(size_t)i * (size_t)nc + (size_t)i];
                        mat[(size_t)i * (size_t)nc + (size_t)i] = inv_d;
                        for (int j = 0; j < i; j++) {
                            double sum = 0.0;
                            for (int k = j; k < i; k++) {
                                sum += mat[(size_t)i * (size_t)nc + (size_t)k] *
                                       mat[(size_t)k * (size_t)nc + (size_t)j];
                            }
                            mat[(size_t)i * (size_t)nc + (size_t)j] = -sum * inv_d;
                        }
                    }
                    /* Now lower triangle of mat holds Y = L_c^{-1}.
                     * Diagonal of M^{-1} = column norm squared of Y: diag_m[j] = sum_{k=j}^{nc-1} Y[k, j]^2. */
                    for (int j = 0; j < nc; j++) {
                        double s2 = 0.0;
                        for (int k = j; k < nc; k++) {
                            double ykj = mat[(size_t)k * (size_t)nc + (size_t)j];
                            s2 += ykj * ykj;
                        }
                        rmean[j] = s2; /* diag(M^{-1}) */
                    }

                    double r_sum = 0.0, rat_sum = 0.0;
                    double wba_num = 0.0, wba_den = 0.0;
                    double whb_num = 0.0, whb_den = 0.0;
                    double waa_num = 0.0, waa_den = 0.0;
                    int npairs = 0;
                    for (int i = 0; i < nc; i++) {
                        int gi = cidx[i];
                        const int16_t* dgi = dist + (size_t)gi * (size_t)n;
                        for (int j = i + 1; j < nc; j++) {
                            int gj = cidx[j];
                            double dot_ij = 0.0;
                            for (int k = j; k < nc; k++) {
                                dot_ij += mat[(size_t)k * (size_t)nc + (size_t)i] *
                                          mat[(size_t)k * (size_t)nc + (size_t)j];
                            }
                            double rij = rmean[i] + rmean[j] - 2.0 * dot_ij;
                            if (rij < 0.0) rij = 0.0;
                            double dij = (double)dgi[gj];
                            if (dij < 1.0) dij = 1.0;
                            double rat = rij / dij;
                            r_sum += rij;
                            rat_sum += rat;
                            npairs++;

                            double wba = r_base[gi] * (double)arom[gj] + (double)arom[gi] * r_base[gj];
                            if (wba > 0.0) { wba_num += wba * rat; wba_den += wba; }
                            double whb = hbd_eff[gi] * hba_eff[gj] + hba_eff[gi] * hbd_eff[gj];
                            if (whb > 0.0) { whb_num += whb * rat; whb_den += whb; }
                            double waa = (double)(arom[gi] & arom[gj]);
                            if (waa > 0.0) { waa_num += rat; waa_den += 1.0; }
                        }
                    }
                    if (npairs > 0) {
                        values[QO_EffRes_Mean].d  = r_sum   / (double)npairs;
                        values[QO_EffRes_Ratio].d = rat_sum / (double)npairs;
                    }
                    if (wba_den > 1e-9) values[QO_EffRes_BaseArom].d = wba_num / wba_den;
                    if (whb_den > 1e-9) values[QO_EffRes_HBD_HBA].d  = whb_num / whb_den;
                    if (waa_den > 1e-9) values[QO_EffRes_AromArom].d = waa_num / waa_den;
                }

                if (mbuf != stack_mat) free(mbuf);
            }
        }
    }

    /* ---- 15. Write Remaining Scalar Outputs ---- */
    values[QO_MicroPKa_AcidMin].d     = pka_acid_min;
    values[QO_MicroPKa_BaseMax].d     = pka_base_max;
    values[QO_MicroPKa_AcidStrSum].d  = acid_str_sum;
    values[QO_MicroPKa_BaseStrSum].d  = base_str_sum;
    values[QO_HH_NeutralFrac74].d     = neut_frac;
    values[QO_HH_AnionFrac74].d       = anion_frac;
    values[QO_HH_CationFrac74].d      = cation_frac;
    values[QO_HH_NetCharge74].d       = cation_frac - anion_frac;
    values[QO_HH_AbsCharge74].d       = cation_frac + anion_frac;
    values[QO_HH_LogD74Shift].d       = hh_sh_74;
    values[QO_HH_EstLogD74].d         = wclogp_tot + hh_sh_74;
    values[QO_HH_Zwitterion74].d      = anion_frac < cation_frac ? anion_frac : cation_frac;
    values[QO_BaseSite_Shield].d      = base_shield;
    values[QO_BaseSite_PhiI].d        = base_phi;
    values[QO_AcidSite_Shield].d      = acid_shield;
    values[QO_PermCatAndOxide].d      = (double)(perm_cat + dipolar_ox);
    values[QO_HH_LogDShift_pH50].d    = hh_sh_50;
    values[QO_HH_LogDShift_pH65].d    = hh_sh_65;
    values[QO_HH_LogDShift_pH90].d    = hh_sh_90;
    values[QO_HH_LogDSlope_74].d      = hh_sh_79 - hh_sh_69;
    values[QO_HH_EstLogD50].d         = wclogp_tot + hh_sh_50;
    values[QO_HH_EstLogD65].d         = wclogp_tot + hh_sh_65;
    values[QO_HH_EstLogD90].d         = wclogp_tot + hh_sh_90;
    values[QO_Zwitterion_Prox].d      = zwit_prox;
    values[QO_IonSite_BornShield].d   = ion_wt_sum > 1e-6 ? ion_wt_born / ion_wt_sum : 0.0;

    for (int b = 0; b < 7; b++) values[QO_COSMO2D_Sig_m30 + b].d = cosmo_prof[b];
    values[QO_COSMO2D_MisfitPos].d    = cosmo_mpos;
    values[QO_COSMO2D_MisfitNeg].d    = cosmo_mneg;
    values[QO_COSMO2D_HBDon].d        = cosmo_hbd;
    values[QO_COSMO2D_HBAcc].d        = cosmo_hba;
    values[QO_COSMO2D_NonpolarFrac].d = cosmo_prof[3] / (cosmo_area + 1e-9);
    values[QO_COSMO2D_HBSelfProd].d   = sqrt(cosmo_hbd * cosmo_hba);
    values[QO_HBA_EffSum].d           = hba_sum;
    values[QO_HBD_EffSum].d           = hbd_sum + lser_a_polch;
    values[QO_HBA_EffMax].d           = hba_max;
    values[QO_HBD_EffMax].d           = hbd_max;
    values[QO_QPi_AbsSum].d           = qpi_abs_sum;
    values[QO_QPi_AbsMax].d           = qpi_abs_max;
    values[QO_HBConv1_Max].d          = hb1_max1;
    values[QO_HBConv1_Top2].d         = hb1_top2;
    values[QO_AromLactam_Pol].d       = arom_lac_pol;
    values[QO_Imide_Pol].d            = imide_pol;
    values[QO_Quinone_Pol].d          = quinone_pol;
    values[QO_AromLactam_NCount].d    = (double)arom_lac_cnt;
    values[QO_COSMO74_MisfitPos].d    = c74_mpos;
    values[QO_COSMO74_MisfitNeg].d    = c74_mneg;
    values[QO_COSMO74_HBDon].d        = c74_hbd;
    values[QO_COSMO74_HBAcc].d        = c74_hba;
    values[QO_LSER_V_McGowan].d       = mcgowan_v;
    values[QO_LSER_E_ExcessRefr].d    = lser_e;
    values[QO_LSER_S_BondDipSq].d     = bond_dip_sq;
    values[QO_LSER_S_PiPolz].d        = pi_polz;
    values[QO_LSER_A_PolCH].d         = lser_a_polch;
    values[QO_LSER_B_Phosphoryl].d    = lser_b_phosph;
    values[QO_Cavity_Dispersion].d    = cav_disp;
    values[QO_Cavity_AreaTot].d       = cav_area_tot;
    values[QO_Cavity_AreaNonpol].d    = cav_area_tot > cav_area_pol ? cav_area_tot - cav_area_pol : 0.0;
    values[QO_Cavity_AreaPolar].d     = cav_area_pol;
    values[QO_Cavity_PolarFrac].d     = cav_area_pol / (cav_area_tot + 1e-9);
    values[QO_Exposed_LogP].d         = exposed_logp;

    for (int k = 0; k < 12; k++) values[QO_AFPSA_OH_Aliph + k].d = afpsa[k];
    for (int k = 0; k < 32; k++) values[QO_ChemSurf_00 + k].d = csurf[k];

    values[QO_RotFrac_Linker].d       = rot_frac_linker;
    values[QO_ArRing_Count].d         = (double)ar_ring_cnt;
    values[QO_ArRing_HeteroCount].d   = (double)ar_hetero_cnt;
    values[QO_ArRing_MaxFused].d      = (double)ar_max_fused;
    values[QO_ArRing_PhiMin].d        = ar_phi_min;
    values[QO_ArRing_PhiMax].d        = ar_phi_max;
    values[QO_ArRing_PhiSpan].d       = ar_phi_max - ar_phi_min;
    values[QO_ArRing_QMin].d          = ar_q_min;
    values[QO_ArRing_QMax].d          = ar_q_max;
    values[QO_ArRing_PolzMax].d       = ar_polz_max;

    values[QO_BaseEnv_LogP].d         = b_lp;
    values[QO_BaseEnv_PhiI].d         = b_ph;
    values[QO_BaseEnv_GBSelf].d       = b_gb;
    values[QO_BaseEnv_RingFrac].d     = b_rf;
    values[QO_HBDEnv_LogP].d          = d_lp;
    values[QO_HBDEnv_PhiI].d          = d_ph;
    values[QO_HBDEnv_StericAcc].d     = d_acc;
    values[QO_HBAEnv_LogP].d          = a_lp;
    values[QO_HBAEnv_PhiI].d          = a_ph;
    values[QO_HBAEnv_StericAcc].d     = a_acc;
    values[QO_C_Surf_Alkyl].d         = c_alkyl;
    values[QO_C_Surf_AlphaHet].d      = c_alpha;
    values[QO_C_Surf_Polar].d         = c_polar;
    values[QO_C_Surf_HyperEWG].d      = c_ewg;
    values[QO_Hal_Surf_F_Aliph].d     = f_aliph;
    values[QO_Hal_Surf_F_Arom].d      = f_arom;
    values[QO_Hal_Surf_ClBrI_Aliph].d = hal_aliph;
    values[QO_Hal_Surf_ClBrI_Arom].d  = hal_arom;
    values[QO_S_Surf_ThioArom].d      = s_thio;
    values[QO_P_Surf_OxoThio].d       = p_oxth;

    values[QO_Base_AlphaDegMax].d     = b_adeg;
    values[QO_Base_AlphaQuat].d       = b_aquat;
    values[QO_Base_Vol_d2].d          = b_vd2;
    values[QO_Base_Vol_d3].d          = b_vd3;
    values[QO_Base_EWG_d2].d          = b_ewg2;
    values[QO_HBD_Vol_d2].d           = d_vd2;
    values[QO_HBD_AlphaDegMax].d      = d_adeg;
    values[QO_AmideBond_Count].d      = n_amide_bonds;
    values[QO_Sp3_CH_Branch].d        = sp3_ch_br;
    values[QO_Sp3_Quat_Branch].d      = sp3_quat_br;
    values[QO_CF_Gem_Count].d         = cf_gem_cnt;
    values[QO_Macrocycle_MaxSize].d   = macro_max;
    values[QO_StericCrowd_Mean].d     = crowd_sum / (double)n;

    values[QO_AcidBase_Chelate].d     = acid_base_chelate;
    values[QO_Motif_GemPolyO].d       = gem_poly_o;
    values[QO_Motif_GemPolyN].d       = gem_poly_n;
    values[QO_Motif_PolAlphaBranch].d = pol_nb_cnt > 0 ? pol_nb_sum / (double)pol_nb_cnt : 0.0;
    values[QO_Motif_RingHetFrac].d    = n_ring_atoms > 0 ? (double)n_ring_het / (double)n_ring_atoms : 0.0;
    values[QO_Motif_RingHetMax].d     = ring_het_max;
    values[QO_Motif_FusedAtomFrac].d  = fused_atom_frac;
    values[QO_Motif_Sp3Bridge].d      = sp3_bridge;

    for (int k = 0; k < 32; k++) values[QO_TopoTorsion_00 + k].d = tt_cnt[k];
    values[QO_Triplet_CyclicAmidine].d = tr_cyc_am;
    values[QO_Triplet_AcycAmidine].d   = tr_acyc_am;
    values[QO_Triplet_BaseAlphaBr].d   = tr_ba_br;
    values[QO_Triplet_BaseAlphaQuat].d = tr_ba_qt;
    values[QO_Triplet_HEA_Bridge].d    = tr_hea;
    values[QO_Triplet_Statine_Bridge].d = tr_stat;
    values[QO_Triplet_Sulfonamide].d   = tr_sulf;
    values[QO_Triplet_SecAmide].d      = tr_sec_am;
    values[QO_Triplet_TertAmide].d     = tr_tert_am;
    values[QO_Triplet_UreaCarbamate].d = tr_urea;
    values[QO_Triplet_ArylF_CF3].d     = tr_arf;
    values[QO_Triplet_ArOrthoSub].d    = tr_ar_ortho;
    values[QO_Triplet_ArMetaSub].d     = tr_ar_meta;
    values[QO_Triplet_ArParaSub].d     = tr_ar_para;
    values[QO_Triplet_AliphRingN].d    = tr_al_rn;
    values[QO_Triplet_HeteroArRing].d  = tr_het_ar;

    /* Final NaN/Inf sanitation */
    for (int k = 0; k < NUM_QSAR_ORIG_DESCRIPTORS; k++) {
        if (!isfinite(values[k].d)) values[k].d = 0.0;
    }

    if (pka_buf && pka_buf != stack_pka) free(pka_buf);
    if (dbuf != stack_dbl) free(dbuf);
    if (ibuf != stack_int) free(ibuf);
    if (ubuf != stack_u8)  free(ubuf);
    return NUM_QSAR_ORIG_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_orig_all, NUM_QSAR_ORIG_DESCRIPTORS)

/* ============================================================================
 * Descriptor Registration Table (551 Descriptors)
 * ============================================================================ */

#define QSAR_ORIG_LIST(X) \
    /* 1. Hammett-Taft Micro-pKa & Multi-pH Speciation (25) */ \
    X(MicroPKa_AcidMin, DESC_CATEGORY_ELECTRONIC, "Strongest Hammett-Taft inductive acidic micro-pKa") \
    X(MicroPKa_BaseMax, DESC_CATEGORY_ELECTRONIC, "Strongest Hammett-Taft inductive basic micro-pKa") \
    X(MicroPKa_AcidStrSum, DESC_CATEGORY_ELECTRONIC, "Sum of acidic micro-pKa strengths below pKa 12") \
    X(MicroPKa_BaseStrSum, DESC_CATEGORY_ELECTRONIC, "Sum of basic micro-pKa strengths above pKa 2") \
    X(HH_NeutralFrac74, DESC_CATEGORY_PROPERTIES, "Henderson-Hasselbalch neutral microspecies fraction at pH 7.4") \
    X(HH_AnionFrac74, DESC_CATEGORY_ELECTRONIC, "Henderson-Hasselbalch anionic charge sum at pH 7.4") \
    X(HH_CationFrac74, DESC_CATEGORY_ELECTRONIC, "Henderson-Hasselbalch cationic charge sum at pH 7.4") \
    X(HH_NetCharge74, DESC_CATEGORY_ELECTRONIC, "Henderson-Hasselbalch expected net formal charge at pH 7.4") \
    X(HH_AbsCharge74, DESC_CATEGORY_ELECTRONIC, "Henderson-Hasselbalch expected total ionic charge at pH 7.4") \
    X(HH_LogD74Shift, DESC_CATEGORY_PROPERTIES, "Analytical Henderson-Hasselbalch logD ionization shift at pH 7.4") \
    X(HH_EstLogD74, DESC_CATEGORY_PROPERTIES, "Analytical WCLogP plus Henderson-Hasselbalch shift at pH 7.4") \
    X(HH_Zwitterion74, DESC_CATEGORY_ELECTRONIC, "Expected zwitterionic character min(anion, cation) at pH 7.4") \
    X(BaseSite_Shield, DESC_CATEGORY_STERIC, "Steric shielding around strongest basic site") \
    X(BaseSite_PhiI, DESC_CATEGORY_ELECTRONIC, "Taft inductive field at strongest basic site") \
    X(AcidSite_Shield, DESC_CATEGORY_STERIC, "Steric shielding around strongest acidic site") \
    X(PermCatAndOxide, DESC_CATEGORY_ELECTRONIC, "Permanent quaternary cation and dipolar oxide count") \
    X(HH_LogDShift_pH50, DESC_CATEGORY_PROPERTIES, "Analytical Henderson-Hasselbalch logD shift at pH 5.0") \
    X(HH_LogDShift_pH65, DESC_CATEGORY_PROPERTIES, "Analytical Henderson-Hasselbalch logD shift at pH 6.5") \
    X(HH_LogDShift_pH90, DESC_CATEGORY_PROPERTIES, "Analytical Henderson-Hasselbalch logD shift at pH 9.0") \
    X(HH_LogDSlope_74, DESC_CATEGORY_PROPERTIES, "Ionization logD slope d(logD)/dpH around pH 7.4") \
    X(HH_EstLogD50, DESC_CATEGORY_PROPERTIES, "Analytical WCLogP plus Henderson-Hasselbalch shift at pH 5.0") \
    X(HH_EstLogD65, DESC_CATEGORY_PROPERTIES, "Analytical WCLogP plus Henderson-Hasselbalch shift at pH 6.5") \
    X(HH_EstLogD90, DESC_CATEGORY_PROPERTIES, "Analytical WCLogP plus Henderson-Hasselbalch shift at pH 9.0") \
    X(Zwitterion_Prox, DESC_CATEGORY_ELECTRONIC, "Intramolecular zwitterion salt-bridge proximity at pH 7.4") \
    X(IonSite_BornShield, DESC_CATEGORY_STERIC, "Ionization-weighted average Born radius of charged sites") \
    /* 2. COSMO-2D, GB-2D, Lactam/Imide V2, HydOverlap & LSER (62) */ \
    X(COSMO2D_Sig_m30, DESC_CATEGORY_ELECTRONIC, "COSMO-2D sigma-profile surface area at sigma=-3.0") \
    X(COSMO2D_Sig_m18, DESC_CATEGORY_ELECTRONIC, "COSMO-2D sigma-profile surface area at sigma=-1.8") \
    X(COSMO2D_Sig_m08, DESC_CATEGORY_ELECTRONIC, "COSMO-2D sigma-profile surface area at sigma=-0.8") \
    X(COSMO2D_Sig_00, DESC_CATEGORY_PROPERTIES, "COSMO-2D nonpolar sigma-profile surface area at sigma=0.0") \
    X(COSMO2D_Sig_p08, DESC_CATEGORY_ELECTRONIC, "COSMO-2D sigma-profile surface area at sigma=+0.8") \
    X(COSMO2D_Sig_p18, DESC_CATEGORY_ELECTRONIC, "COSMO-2D sigma-profile surface area at sigma=+1.8") \
    X(COSMO2D_Sig_p30, DESC_CATEGORY_ELECTRONIC, "COSMO-2D sigma-profile surface area at sigma=+3.0") \
    X(COSMO2D_MisfitPos, DESC_CATEGORY_ENERGETIC, "COSMO-2D positive surface charge misfit integral") \
    X(COSMO2D_MisfitNeg, DESC_CATEGORY_ENERGETIC, "COSMO-2D negative surface charge misfit integral") \
    X(COSMO2D_HBDon, DESC_CATEGORY_ENERGETIC, "COSMO-2D H-bond donor surface charge excess") \
    X(COSMO2D_HBAcc, DESC_CATEGORY_ENERGETIC, "COSMO-2D H-bond acceptor surface charge excess") \
    X(COSMO2D_NonpolarFrac, DESC_CATEGORY_PROPERTIES, "COSMO-2D nonpolar surface fraction") \
    X(COSMO2D_HBSelfProd, DESC_CATEGORY_ENERGETIC, "COSMO-2D geometric mean of H-bond donor and acceptor excess") \
    X(HBA_EffSum, DESC_CATEGORY_ELECTRONIC, "Inductively and sterically modulated total HBA strength") \
    X(HBD_EffSum, DESC_CATEGORY_ELECTRONIC, "Inductively and sterically modulated total HBD strength") \
    X(HBD_ExtSum, DESC_CATEGORY_ELECTRONIC, "External HBD strength after flexible IMHB quenching") \
    X(FlexIMHB_Quench, DESC_CATEGORY_ENERGETIC, "Flexible intramolecular H-bond donor quenching") \
    X(RigidHB_Coop, DESC_CATEGORY_ENERGETIC, "Rigid cooperative H-bond donor enhancement") \
    X(HBA_EffMax, DESC_CATEGORY_ELECTRONIC, "Maximum atomic modulated HBA strength") \
    X(HBD_EffMax, DESC_CATEGORY_ELECTRONIC, "Maximum atomic modulated HBD strength") \
    X(QPi_AbsSum, DESC_CATEGORY_ELECTRONIC, "Total absolute pi-mesomeric charge transfer") \
    X(QPi_AbsMax, DESC_CATEGORY_ELECTRONIC, "Maximum atomic pi-mesomeric charge shift") \
    X(GB2D_Self, DESC_CATEGORY_ENERGETIC, "2D Generalized Born atomic self-solvation energy") \
    X(GB2D_SelfPi, DESC_CATEGORY_ENERGETIC, "2D Generalized Born pi-charge self-solvation energy") \
    X(GB2D_Pair, DESC_CATEGORY_ENERGETIC, "2D Generalized Born pairwise electrostatic solvation energy") \
    X(GB2D_Total, DESC_CATEGORY_ENERGETIC, "2D Generalized Born total neutral solvation energy") \
    X(Solv2D_Est, DESC_CATEGORY_ENERGETIC, "First-principles 2D solvation free-energy proxy") \
    X(HBConv1_Max, DESC_CATEGORY_ELECTRONIC, "Maximum 1-hop graph-convolved H-bond hotspot") \
    X(HBConv1_Top2, DESC_CATEGORY_ELECTRONIC, "Mean of top-2 1-hop graph-convolved H-bond hotspots") \
    X(AromLactam_Pol, DESC_CATEGORY_ELECTRONIC, "Aromatic lactam/pyridone/nucleobase resonance polarity") \
    X(Imide_Pol, DESC_CATEGORY_ELECTRONIC, "Cyclic/acyclic imide cooperative donor polarity") \
    X(Quinone_Pol, DESC_CATEGORY_ELECTRONIC, "Conjugated ring-dione quinone acceptor polarity") \
    X(AromLactam_NCount, DESC_CATEGORY_COUNTS, "Count of aromatic-perceived lactam/imide ring nitrogens") \
    X(LSER_HydEst, DESC_CATEGORY_ENERGETIC, "Analytical Abraham LSER hydration free-energy proxy") \
    X(PolyolOxide_Score, DESC_CATEGORY_PROPERTIES, "Vicinal polyol cooperative H-bond and dipolar oxide score") \
    X(GB2D_pH74_Self, DESC_CATEGORY_ENERGETIC, "pH-7.4 Boltzmann-ionized 2D Generalized Born self energy") \
    X(GB2D_pH74_Pair, DESC_CATEGORY_ENERGETIC, "pH-7.4 Boltzmann-ionized 2D Generalized Born pair energy") \
    X(GB2D_pH74_Total, DESC_CATEGORY_ENERGETIC, "pH-7.4 Boltzmann-ionized 2D Generalized Born total energy") \
    X(GB2D_IonDelta, DESC_CATEGORY_ENERGETIC, "Born desolvation energy delta upon pH-7.4 ionization") \
    X(COSMO74_MisfitPos, DESC_CATEGORY_ENERGETIC, "pH-7.4 COSMO-2D positive surface charge misfit") \
    X(COSMO74_MisfitNeg, DESC_CATEGORY_ENERGETIC, "pH-7.4 COSMO-2D negative surface charge misfit") \
    X(COSMO74_HBDon, DESC_CATEGORY_ENERGETIC, "pH-7.4 COSMO-2D H-bond donor surface excess") \
    X(COSMO74_HBAcc, DESC_CATEGORY_ENERGETIC, "pH-7.4 COSMO-2D H-bond acceptor surface excess") \
    X(Solv2D_Est_pH74, DESC_CATEGORY_ENERGETIC, "First-principles 2D solvation proxy at pH 7.4") \
    X(HB_Overlap_d2, DESC_CATEGORY_ENERGETIC, "Hydration-shell H-bond overlap at lag d=2") \
    X(HB_Overlap_d3, DESC_CATEGORY_ENERGETIC, "Hydration-shell H-bond overlap at lag d=3") \
    X(HB_Overlap_d4, DESC_CATEGORY_ENERGETIC, "Hydration-shell H-bond overlap at lag d=4") \
    X(IMHB_5Ring, DESC_CATEGORY_ENERGETIC, "5-membered intramolecular H-bond propensity") \
    X(IMHB_6Ring, DESC_CATEGORY_ENERGETIC, "6-membered intramolecular H-bond propensity") \
    X(IMHB_AromOrtho, DESC_CATEGORY_ENERGETIC, "Rigid ring-bridged ortho intramolecular H-bond score") \
    X(LSER_V_McGowan, DESC_CATEGORY_STERIC, "Exact McGowan characteristic molecular volume (100 cm3/mol)") \
    X(LSER_E_ExcessRefr, DESC_CATEGORY_PROPERTIES, "Analytical Abraham LSER excess molar refractivity proxy") \
    X(LSER_S_BondDipSq, DESC_CATEGORY_ELECTRONIC, "Sum of squared topological bond dipoles") \
    X(LSER_S_PiPolz, DESC_CATEGORY_ELECTRONIC, "Sterically exposed pi-system polarizability") \
    X(LSER_A_PolCH, DESC_CATEGORY_ELECTRONIC, "Inductively polarized C-H hydrogen-bond donor acidity") \
    X(LSER_B_Phosphoryl, DESC_CATEGORY_ELECTRONIC, "Phosphoryl and sulfoxide hyper-basicity contribution") \
    X(Cavity_Dispersion, DESC_CATEGORY_ENERGETIC, "Sterically exposed atomic dispersion sum") \
    X(Cavity_AreaTot, DESC_CATEGORY_STERIC, "Total sterically exposed molecular surface area proxy") \
    X(Cavity_AreaNonpol, DESC_CATEGORY_STERIC, "Nonpolar sterically exposed surface area proxy") \
    X(Cavity_AreaPolar, DESC_CATEGORY_STERIC, "Polar sterically exposed surface area proxy") \
    X(Cavity_PolarFrac, DESC_CATEGORY_RATIOS, "Exposed polar surface area fraction") \
    X(Exposed_LogP, DESC_CATEGORY_PROPERTIES, "Steric-accessibility weighted Wildman-Crippen LogP") \
    /* 3. AFPSA (12) + ChemSurf32 (32) */ \
    X(AFPSA_OH_Aliph, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: aliphatic OH") \
    X(AFPSA_OH_AromAcid, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: phenol and carboxylic OH") \
    X(AFPSA_NH_AmineCat, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: basic and cationic amine") \
    X(AFPSA_NH_AmideLactam, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: amide and lactam NH") \
    X(AFPSA_NH_Arom, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: aromatic pyrrole/indole NH") \
    X(AFPSA_CO_AmideLactam, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: amide/lactam carbonyl O") \
    X(AFPSA_CO_KetoneEster, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: ketone/ester carbonyl O") \
    X(AFPSA_O_EtherEster, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: ether and ester oxygen") \
    X(AFPSA_SO_SO2, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: sulfoxide/sulfone/phosphoryl O") \
    X(AFPSA_NO2_CN, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: nitro and nitrile") \
    X(AFPSA_N_AromBase, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: basic aromatic N") \
    X(AFPSA_Halogen, DESC_CATEGORY_PROPERTIES, "Accessible functional polar surface: exposed halogen") \
    X(ChemSurf_00, DESC_CATEGORY_STERIC, "Exposed surface area: primary sp3 alkyl C") \
    X(ChemSurf_01, DESC_CATEGORY_STERIC, "Exposed surface area: secondary sp3 alkyl C") \
    X(ChemSurf_02, DESC_CATEGORY_STERIC, "Exposed surface area: tertiary sp3 alkyl C") \
    X(ChemSurf_03, DESC_CATEGORY_STERIC, "Exposed surface area: quaternary sp3 alkyl C") \
    X(ChemSurf_04, DESC_CATEGORY_STERIC, "Exposed surface area: heteroatom-bonded sp3 C") \
    X(ChemSurf_05, DESC_CATEGORY_STERIC, "Exposed surface area: non-aromatic sp2 C") \
    X(ChemSurf_06, DESC_CATEGORY_STERIC, "Exposed surface area: unsubstituted aromatic CH") \
    X(ChemSurf_07, DESC_CATEGORY_STERIC, "Exposed surface area: carbon-substituted aromatic C") \
    X(ChemSurf_08, DESC_CATEGORY_STERIC, "Exposed surface area: heteroatom-substituted aromatic C") \
    X(ChemSurf_09, DESC_CATEGORY_STERIC, "Exposed surface area: carbonyl C") \
    X(ChemSurf_10, DESC_CATEGORY_STERIC, "Exposed surface area: carboxyl C") \
    X(ChemSurf_11, DESC_CATEGORY_STERIC, "Exposed surface area: amidine/guanidine/nitrile C") \
    X(ChemSurf_12, DESC_CATEGORY_STERIC, "Exposed surface area: primary/secondary aliphatic amine N") \
    X(ChemSurf_13, DESC_CATEGORY_STERIC, "Exposed surface area: tertiary aliphatic amine N") \
    X(ChemSurf_14, DESC_CATEGORY_STERIC, "Exposed surface area: aniline-like aromatic-bonded N") \
    X(ChemSurf_15, DESC_CATEGORY_STERIC, "Exposed surface area: secondary amide NH") \
    X(ChemSurf_16, DESC_CATEGORY_STERIC, "Exposed surface area: tertiary amide N") \
    X(ChemSurf_17, DESC_CATEGORY_STERIC, "Exposed surface area: aromatic-ring lactam/imide N") \
    X(ChemSurf_18, DESC_CATEGORY_STERIC, "Exposed surface area: basic pyridine-like aromatic N") \
    X(ChemSurf_19, DESC_CATEGORY_STERIC, "Exposed surface area: pyrrole/indole-like aromatic NH") \
    X(ChemSurf_20, DESC_CATEGORY_STERIC, "Exposed surface area: nitro and nitrile N") \
    X(ChemSurf_21, DESC_CATEGORY_STERIC, "Exposed surface area: cationic nitrogen") \
    X(ChemSurf_22, DESC_CATEGORY_STERIC, "Exposed surface area: aliphatic alcohol OH") \
    X(ChemSurf_23, DESC_CATEGORY_STERIC, "Exposed surface area: phenolic and carboxylic OH") \
    X(ChemSurf_24, DESC_CATEGORY_STERIC, "Exposed surface area: amide/lactam carbonyl O") \
    X(ChemSurf_25, DESC_CATEGORY_STERIC, "Exposed surface area: ketone/aldehyde/ester carbonyl O") \
    X(ChemSurf_26, DESC_CATEGORY_STERIC, "Exposed surface area: aliphatic ether O") \
    X(ChemSurf_27, DESC_CATEGORY_STERIC, "Exposed surface area: aryl ether and ester O") \
    X(ChemSurf_28, DESC_CATEGORY_STERIC, "Exposed surface area: sulfonyl/sulfoxide/phosphoryl/nitro O") \
    X(ChemSurf_29, DESC_CATEGORY_STERIC, "Exposed surface area: aromatic fluorine") \
    X(ChemSurf_30, DESC_CATEGORY_STERIC, "Exposed surface area: aliphatic fluorine and heavy halogens") \
    X(ChemSurf_31, DESC_CATEGORY_STERIC, "Exposed surface area: sulfur and phosphorus") \
    /* 4. 13-Pair PhRDF (52) + 3-Pair CosmoRDF (9) */ \
    X(PhRDF_BaseHyd_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-Hydrophobe R=2.0") \
    X(PhRDF_BaseHyd_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-Hydrophobe R=4.0") \
    X(PhRDF_BaseHyd_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-Hydrophobe R=6.0") \
    X(PhRDF_BaseHyd_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-Hydrophobe R=8.5") \
    X(PhRDF_HBD_HBA_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-HBA R=2.0") \
    X(PhRDF_HBD_HBA_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-HBA R=4.0") \
    X(PhRDF_HBD_HBA_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-HBA R=6.0") \
    X(PhRDF_HBD_HBA_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-HBA R=8.5") \
    X(PhRDF_HBD_Arom_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-Aromatic R=2.0") \
    X(PhRDF_HBD_Arom_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-Aromatic R=4.0") \
    X(PhRDF_HBD_Arom_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-Aromatic R=6.0") \
    X(PhRDF_HBD_Arom_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-Aromatic R=8.5") \
    X(PhRDF_AromArom_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Arom-Arom R=2.0") \
    X(PhRDF_AromArom_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Arom-Arom R=4.0") \
    X(PhRDF_AromArom_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Arom-Arom R=6.0") \
    X(PhRDF_AromArom_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Arom-Arom R=8.5") \
    X(PhRDF_HBA_Hyd_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBA-Hydrophobe R=2.0") \
    X(PhRDF_HBA_Hyd_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBA-Hydrophobe R=4.0") \
    X(PhRDF_HBA_Hyd_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBA-Hydrophobe R=6.0") \
    X(PhRDF_HBA_Hyd_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBA-Hydrophobe R=8.5") \
    X(PhRDF_BaseHBD_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-HBD R=2.0") \
    X(PhRDF_BaseHBD_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-HBD R=4.0") \
    X(PhRDF_BaseHBD_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-HBD R=6.0") \
    X(PhRDF_BaseHBD_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-HBD R=8.5") \
    X(PhRDF_BaseArom_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-Aromatic R=2.0") \
    X(PhRDF_BaseArom_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-Aromatic R=4.0") \
    X(PhRDF_BaseArom_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-Aromatic R=6.0") \
    X(PhRDF_BaseArom_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-Aromatic R=8.5") \
    X(PhRDF_HalArom_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Halogen-Aromatic R=2.0") \
    X(PhRDF_HalArom_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Halogen-Aromatic R=4.0") \
    X(PhRDF_HalArom_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Halogen-Aromatic R=6.0") \
    X(PhRDF_HalArom_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Halogen-Aromatic R=8.5") \
    X(PhRDF_HBD_HBD_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-HBD R=2.0") \
    X(PhRDF_HBD_HBD_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-HBD R=4.0") \
    X(PhRDF_HBD_HBD_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-HBD R=6.0") \
    X(PhRDF_HBD_HBD_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBD-HBD R=8.5") \
    X(PhRDF_HBA_HBA_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBA-HBA R=2.0") \
    X(PhRDF_HBA_HBA_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBA-HBA R=4.0") \
    X(PhRDF_HBA_HBA_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBA-HBA R=6.0") \
    X(PhRDF_HBA_HBA_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF HBA-HBA R=8.5") \
    X(PhRDF_BaseHBA_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-HBA R=2.0") \
    X(PhRDF_BaseHBA_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-HBA R=4.0") \
    X(PhRDF_BaseHBA_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-HBA R=6.0") \
    X(PhRDF_BaseHBA_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Base-HBA R=8.5") \
    X(PhRDF_AcidBase_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Acid-Base R=2.0") \
    X(PhRDF_AcidBase_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Acid-Base R=4.0") \
    X(PhRDF_AcidBase_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Acid-Base R=6.0") \
    X(PhRDF_AcidBase_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Acid-Base R=8.5") \
    X(PhRDF_AcidHyd_20, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Acid-Hydrophobe R=2.0") \
    X(PhRDF_AcidHyd_40, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Acid-Hydrophobe R=4.0") \
    X(PhRDF_AcidHyd_60, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Acid-Hydrophobe R=6.0") \
    X(PhRDF_AcidHyd_85, DESC_CATEGORY_PROPERTIES, "Continuous Pharmacophore RDF Acid-Hydrophobe R=8.5") \
    X(CosmoRDF_PosNeg_20, DESC_CATEGORY_ELECTRONIC, "COSMO-2D surface-charge excess RDF Pos-Neg R=2.0") \
    X(CosmoRDF_PosNeg_40, DESC_CATEGORY_ELECTRONIC, "COSMO-2D surface-charge excess RDF Pos-Neg R=4.0") \
    X(CosmoRDF_PosNeg_65, DESC_CATEGORY_ELECTRONIC, "COSMO-2D surface-charge excess RDF Pos-Neg R=6.5") \
    X(CosmoRDF_NegNeg_20, DESC_CATEGORY_ELECTRONIC, "COSMO-2D surface-charge excess RDF Neg-Neg R=2.0") \
    X(CosmoRDF_NegNeg_40, DESC_CATEGORY_ELECTRONIC, "COSMO-2D surface-charge excess RDF Neg-Neg R=4.0") \
    X(CosmoRDF_NegNeg_65, DESC_CATEGORY_ELECTRONIC, "COSMO-2D surface-charge excess RDF Neg-Neg R=6.5") \
    X(CosmoRDF_PosPos_20, DESC_CATEGORY_ELECTRONIC, "COSMO-2D surface-charge excess RDF Pos-Pos R=2.0") \
    X(CosmoRDF_PosPos_40, DESC_CATEGORY_ELECTRONIC, "COSMO-2D surface-charge excess RDF Pos-Pos R=4.0") \
    X(CosmoRDF_PosPos_65, DESC_CATEGORY_ELECTRONIC, "COSMO-2D surface-charge excess RDF Pos-Pos R=6.5") \
    /* 5. TriRDF (21) */ \
    X(Tri_BaseHBDArom_Sum, DESC_CATEGORY_PROPERTIES, "3-point pharmacophore triangle log-weight Base-HBD-Arom") \
    X(Tri_BaseHBDArom_Compact, DESC_CATEGORY_PROPERTIES, "3-point compact pharmacophore triangle Base-HBD-Arom") \
    X(Tri_BaseHBDArom_Extended, DESC_CATEGORY_PROPERTIES, "3-point extended pharmacophore triangle Base-HBD-Arom") \
    X(Tri_BaseHBAHyd_Sum, DESC_CATEGORY_PROPERTIES, "3-point pharmacophore triangle log-weight Base-HBA-Hyd") \
    X(Tri_BaseHBAHyd_Compact, DESC_CATEGORY_PROPERTIES, "3-point compact pharmacophore triangle Base-HBA-Hyd") \
    X(Tri_BaseHBAHyd_Extended, DESC_CATEGORY_PROPERTIES, "3-point extended pharmacophore triangle Base-HBA-Hyd") \
    X(Tri_HBDHBAArom_Sum, DESC_CATEGORY_PROPERTIES, "3-point pharmacophore triangle log-weight HBD-HBA-Arom") \
    X(Tri_HBDHBAArom_Compact, DESC_CATEGORY_PROPERTIES, "3-point compact pharmacophore triangle HBD-HBA-Arom") \
    X(Tri_HBDHBAArom_Extended, DESC_CATEGORY_PROPERTIES, "3-point extended pharmacophore triangle HBD-HBA-Arom") \
    X(Tri_HBDHBAHyd_Sum, DESC_CATEGORY_PROPERTIES, "3-point pharmacophore triangle log-weight HBD-HBA-Hyd") \
    X(Tri_HBDHBAHyd_Compact, DESC_CATEGORY_PROPERTIES, "3-point compact pharmacophore triangle HBD-HBA-Hyd") \
    X(Tri_HBDHBAHyd_Extended, DESC_CATEGORY_PROPERTIES, "3-point extended pharmacophore triangle HBD-HBA-Hyd") \
    X(Tri_AromAromBase_Sum, DESC_CATEGORY_PROPERTIES, "3-point pharmacophore triangle log-weight Arom-Arom-Base") \
    X(Tri_AromAromBase_Compact, DESC_CATEGORY_PROPERTIES, "3-point compact pharmacophore triangle Arom-Arom-Base") \
    X(Tri_AromAromBase_Extended, DESC_CATEGORY_PROPERTIES, "3-point extended pharmacophore triangle Arom-Arom-Base") \
    X(Tri_AromAromHBD_Sum, DESC_CATEGORY_PROPERTIES, "3-point pharmacophore triangle log-weight Arom-Arom-HBD") \
    X(Tri_AromAromHBD_Compact, DESC_CATEGORY_PROPERTIES, "3-point compact pharmacophore triangle Arom-Arom-HBD") \
    X(Tri_AromAromHBD_Extended, DESC_CATEGORY_PROPERTIES, "3-point extended pharmacophore triangle Arom-Arom-HBD") \
    X(Tri_HBAHBA_Arom_Sum, DESC_CATEGORY_PROPERTIES, "3-point pharmacophore triangle log-weight HBA-HBA-Arom") \
    X(Tri_HBAHBA_Arom_Compact, DESC_CATEGORY_PROPERTIES, "3-point compact pharmacophore triangle HBA-HBA-Arom") \
    X(Tri_HBAHBA_Arom_Extended, DESC_CATEGORY_PROPERTIES, "3-point extended pharmacophore triangle HBA-HBA-Arom") \
    /* 6. Zone3 (21) */ \
    X(Zone_Ring_Frac, DESC_CATEGORY_RATIOS, "Murcko 3-zone ring-core heavy atom fraction") \
    X(Zone_Ring_LogP, DESC_CATEGORY_PROPERTIES, "Murcko 3-zone ring-core Crippen LogP sum") \
    X(Zone_Ring_HBA, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone ring-core modulated HBA sum") \
    X(Zone_Ring_HBD, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone ring-core modulated HBD sum") \
    X(Zone_Ring_Base, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone ring-core basicity sum") \
    X(Zone_Ring_Surf, DESC_CATEGORY_STERIC, "Murcko 3-zone ring-core exposed surface") \
    X(Zone_Ring_AbsQ, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone ring-core mean absolute charge") \
    X(Zone_Linker_Frac, DESC_CATEGORY_RATIOS, "Murcko 3-zone inter-ring linker heavy atom fraction") \
    X(Zone_Linker_LogP, DESC_CATEGORY_PROPERTIES, "Murcko 3-zone inter-ring linker Crippen LogP sum") \
    X(Zone_Linker_HBA, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone inter-ring linker modulated HBA sum") \
    X(Zone_Linker_HBD, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone inter-ring linker modulated HBD sum") \
    X(Zone_Linker_Base, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone inter-ring linker basicity sum") \
    X(Zone_Linker_Surf, DESC_CATEGORY_STERIC, "Murcko 3-zone inter-ring linker exposed surface") \
    X(Zone_Linker_AbsQ, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone inter-ring linker mean absolute charge") \
    X(Zone_Term_Frac, DESC_CATEGORY_RATIOS, "Murcko 3-zone terminal side-chain heavy atom fraction") \
    X(Zone_Term_LogP, DESC_CATEGORY_PROPERTIES, "Murcko 3-zone terminal side-chain Crippen LogP sum") \
    X(Zone_Term_HBA, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone terminal side-chain modulated HBA sum") \
    X(Zone_Term_HBD, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone terminal side-chain modulated HBD sum") \
    X(Zone_Term_Base, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone terminal side-chain basicity sum") \
    X(Zone_Term_Surf, DESC_CATEGORY_STERIC, "Murcko 3-zone terminal side-chain exposed surface") \
    X(Zone_Term_AbsQ, DESC_CATEGORY_ELECTRONIC, "Murcko 3-zone terminal side-chain mean absolute charge") \
    /* 7. MDS-2D Shape (11) + Multipoles (5) + USRCAT-2D (32) */ \
    X(MDS2D_Rg, DESC_CATEGORY_STERIC, "Intrinsic Classical-MDS 2D radius of gyration") \
    X(MDS2D_L1, DESC_CATEGORY_STERIC, "Intrinsic Classical-MDS 1st principal semi-axis") \
    X(MDS2D_L2, DESC_CATEGORY_STERIC, "Intrinsic Classical-MDS 2nd principal semi-axis") \
    X(MDS2D_L3, DESC_CATEGORY_STERIC, "Intrinsic Classical-MDS 3rd principal semi-axis") \
    X(MDS2D_Asphericity, DESC_CATEGORY_STERIC, "Intrinsic Classical-MDS shape asphericity") \
    X(MDS2D_NPR1, DESC_CATEGORY_STERIC, "Intrinsic Classical-MDS normalized principal ratio L2/L1") \
    X(MDS2D_NPR2, DESC_CATEGORY_STERIC, "Intrinsic Classical-MDS normalized principal ratio L3/L1") \
    X(MDS2D_BaseAxisPos, DESC_CATEGORY_STERIC, "Strongest basic site position along MDS principal axis") \
    X(MDS2D_BaseCentFrac, DESC_CATEGORY_STERIC, "Strongest basic site relative topological eccentricity") \
    X(MDS2D_HBAxisOffset, DESC_CATEGORY_STERIC, "H-bond center offset along MDS principal axis") \
    X(MDS2D_AromAxisSpan, DESC_CATEGORY_STERIC, "Aromatic span along MDS principal axis") \
    X(MDS_LogP_Dipole, DESC_CATEGORY_PROPERTIES, "Amphiphilic LogP dipole moment along MDS principal axis") \
    X(MDS_Charge74_Dipole, DESC_CATEGORY_ELECTRONIC, "pH-7.4 electrostatic dipole moment along MDS principal axis") \
    X(MDS_Polar_Quad, DESC_CATEGORY_PROPERTIES, "Polar quadrupole moment along MDS principal axis") \
    X(MDS_LogP_Quad, DESC_CATEGORY_PROPERTIES, "Lipophilic quadrupole moment along MDS principal axis") \
    X(MDS_BaseAromSpan, DESC_CATEGORY_STERIC, "Max principal-axis span from basic warhead to aromatic ring") \
    X(USRCAT2D_CTD_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom mean distance to MDS centroid") \
    X(USRCAT2D_CTD_Std, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom std distance to MDS centroid") \
    X(USRCAT2D_CTD_Skew, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom cbrt-skewness to MDS centroid") \
    X(USRCAT2D_CST_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom mean distance to closest-to-centroid") \
    X(USRCAT2D_CST_Std, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom std distance to closest-to-centroid") \
    X(USRCAT2D_CST_Skew, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom cbrt-skewness to closest-to-centroid") \
    X(USRCAT2D_FCT_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom mean distance to farthest-from-centroid") \
    X(USRCAT2D_FCT_Std, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom std distance to farthest-from-centroid") \
    X(USRCAT2D_FCT_Skew, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom cbrt-skewness to farthest-from-centroid") \
    X(USRCAT2D_FTF_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom mean distance to farthest-from-FCT") \
    X(USRCAT2D_FTF_Std, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom std distance to farthest-from-FCT") \
    X(USRCAT2D_FTF_Skew, DESC_CATEGORY_STERIC, "USRCAT-2D all-atom cbrt-skewness to farthest-from-FCT") \
    X(USRCAT2D_Hyd_CTD_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D hydrophobe mean distance to MDS centroid") \
    X(USRCAT2D_Hyd_CTD_Std, DESC_CATEGORY_STERIC, "USRCAT-2D hydrophobe std distance to MDS centroid") \
    X(USRCAT2D_Hyd_FCT_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D hydrophobe mean distance to MDS FCT") \
    X(USRCAT2D_Hyd_FCT_Std, DESC_CATEGORY_STERIC, "USRCAT-2D hydrophobe std distance to MDS FCT") \
    X(USRCAT2D_Arom_CTD_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D aromatic mean distance to MDS centroid") \
    X(USRCAT2D_Arom_CTD_Std, DESC_CATEGORY_STERIC, "USRCAT-2D aromatic std distance to MDS centroid") \
    X(USRCAT2D_Arom_FCT_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D aromatic mean distance to MDS FCT") \
    X(USRCAT2D_Arom_FCT_Std, DESC_CATEGORY_STERIC, "USRCAT-2D aromatic std distance to MDS FCT") \
    X(USRCAT2D_HBD_CTD_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D HBD mean distance to MDS centroid") \
    X(USRCAT2D_HBD_CTD_Std, DESC_CATEGORY_STERIC, "USRCAT-2D HBD std distance to MDS centroid") \
    X(USRCAT2D_HBD_FCT_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D HBD mean distance to MDS FCT") \
    X(USRCAT2D_HBD_FCT_Std, DESC_CATEGORY_STERIC, "USRCAT-2D HBD std distance to MDS FCT") \
    X(USRCAT2D_HBA_CTD_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D HBA mean distance to MDS centroid") \
    X(USRCAT2D_HBA_CTD_Std, DESC_CATEGORY_STERIC, "USRCAT-2D HBA std distance to MDS centroid") \
    X(USRCAT2D_HBA_FCT_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D HBA mean distance to MDS FCT") \
    X(USRCAT2D_HBA_FCT_Std, DESC_CATEGORY_STERIC, "USRCAT-2D HBA std distance to MDS FCT") \
    X(USRCAT2D_Base_CTD_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D basic-site mean distance to MDS centroid") \
    X(USRCAT2D_Base_CTD_Std, DESC_CATEGORY_STERIC, "USRCAT-2D basic-site std distance to MDS centroid") \
    X(USRCAT2D_Base_FCT_Mean, DESC_CATEGORY_STERIC, "USRCAT-2D basic-site mean distance to MDS FCT") \
    X(USRCAT2D_Base_FCT_Std, DESC_CATEGORY_STERIC, "USRCAT-2D basic-site std distance to MDS FCT") \
    /* 8. Effective-Resistance (6) + ArRing Contrast (9) */ \
    X(EffRes_Mean, DESC_CATEGORY_PROPERTIES, "Mean graph-Laplacian effective resistance across pairs") \
    X(EffRes_Ratio, DESC_CATEGORY_RATIOS, "Mean effective-resistance to shortest-path rigidity ratio") \
    X(EffRes_BaseArom, DESC_CATEGORY_RATIOS, "Base-to-Aromatic effective-resistance rigidity ratio") \
    X(EffRes_HBD_HBA, DESC_CATEGORY_RATIOS, "HBD-to-HBA effective-resistance rigidity ratio") \
    X(EffRes_AromArom, DESC_CATEGORY_RATIOS, "Arom-to-Arom effective-resistance rigidity ratio") \
    X(RotFrac_Linker, DESC_CATEGORY_RATIOS, "Rotatable bond fraction within inter-ring linkers") \
    X(ArRing_Count, DESC_CATEGORY_COUNTS, "Count of all-aromatic SSSR rings") \
    X(ArRing_HeteroCount, DESC_CATEGORY_COUNTS, "Count of heteroaromatic SSSR rings") \
    X(ArRing_MaxFused, DESC_CATEGORY_COUNTS, "Largest fused aromatic ring system atom count") \
    X(ArRing_PhiMin, DESC_CATEGORY_ELECTRONIC, "Minimum mean inductive field (most electron-rich aromatic ring)") \
    X(ArRing_PhiMax, DESC_CATEGORY_ELECTRONIC, "Maximum mean inductive field (most electron-poor aromatic ring)") \
    X(ArRing_PhiSpan, DESC_CATEGORY_ELECTRONIC, "Inductive contrast span across aromatic rings") \
    X(ArRing_QMin, DESC_CATEGORY_ELECTRONIC, "Minimum mean partial charge across aromatic rings") \
    X(ArRing_QMax, DESC_CATEGORY_ELECTRONIC, "Maximum mean partial charge across aromatic rings") \
    X(ArRing_PolzMax, DESC_CATEGORY_ELECTRONIC, "Maximum polarizability among aromatic rings") \
    /* 9. Warhead MicroEnv (10) + Electronic Surface (10) + Alpha-Steric/Peptido/Macro (16) */ \
    X(BaseEnv_LogP, DESC_CATEGORY_PROPERTIES, "Local 2-hop Crippen LogP around strongest basic site") \
    X(BaseEnv_PhiI, DESC_CATEGORY_ELECTRONIC, "Local Taft inductive field at strongest basic site") \
    X(BaseEnv_GBSelf, DESC_CATEGORY_ENERGETIC, "Local 2-hop pH-7.4 Born self-solvation around basic site") \
    X(BaseEnv_RingFrac, DESC_CATEGORY_RATIOS, "Local 2-hop ring atom fraction around strongest basic site") \
    X(HBDEnv_LogP, DESC_CATEGORY_PROPERTIES, "Local 2-hop Crippen LogP around strongest HBD site") \
    X(HBDEnv_PhiI, DESC_CATEGORY_ELECTRONIC, "Local Taft inductive field at strongest HBD site") \
    X(HBDEnv_StericAcc, DESC_CATEGORY_STERIC, "Steric accessibility at strongest HBD site") \
    X(HBAEnv_LogP, DESC_CATEGORY_PROPERTIES, "Local 2-hop Crippen LogP around strongest HBA site") \
    X(HBAEnv_PhiI, DESC_CATEGORY_ELECTRONIC, "Local Taft inductive field at strongest HBA site") \
    X(HBAEnv_StericAcc, DESC_CATEGORY_STERIC, "Steric accessibility at strongest HBA site") \
    X(C_Surf_Alkyl, DESC_CATEGORY_STERIC, "Exposed carbon surface with low inductive field (<0.12)") \
    X(C_Surf_AlphaHet, DESC_CATEGORY_STERIC, "Exposed carbon surface alpha to heteroatoms (0.12-0.45)") \
    X(C_Surf_Polar, DESC_CATEGORY_STERIC, "Exposed carbon surface in polar groups (0.45-0.85)") \
    X(C_Surf_HyperEWG, DESC_CATEGORY_STERIC, "Exposed carbon surface under extreme EWG (>=0.85)") \
    X(Hal_Surf_F_Aliph, DESC_CATEGORY_STERIC, "Exposed aliphatic fluorine surface") \
    X(Hal_Surf_F_Arom, DESC_CATEGORY_STERIC, "Exposed aromatic fluorine surface") \
    X(Hal_Surf_ClBrI_Aliph, DESC_CATEGORY_STERIC, "Exposed aliphatic Cl/Br/I surface") \
    X(Hal_Surf_ClBrI_Arom, DESC_CATEGORY_STERIC, "Exposed aromatic Cl/Br/I surface") \
    X(S_Surf_ThioArom, DESC_CATEGORY_STERIC, "Exposed thioether/thiol/aromatic sulfur surface") \
    X(P_Surf_OxoThio, DESC_CATEGORY_STERIC, "Exposed oxo/thio phosphorus surface") \
    X(Base_AlphaDegMax, DESC_CATEGORY_STERIC, "Maximum heavy degree of atoms alpha to basic warhead") \
    X(Base_AlphaQuat, DESC_CATEGORY_COUNTS, "Count of quaternary atoms alpha to basic warhead") \
    X(Base_Vol_d2, DESC_CATEGORY_STERIC, "VdW volume within 2 bonds of basic warhead") \
    X(Base_Vol_d3, DESC_CATEGORY_STERIC, "VdW volume within 3 bonds of basic warhead") \
    X(Base_EWG_d2, DESC_CATEGORY_ELECTRONIC, "Inductive EWG sum within 2 bonds of basic warhead") \
    X(HBD_Vol_d2, DESC_CATEGORY_STERIC, "VdW volume within 2 bonds of strongest HBD") \
    X(HBD_AlphaDegMax, DESC_CATEGORY_STERIC, "Maximum heavy degree alpha to strongest HBD") \
    X(TS_HEA_Score, DESC_CATEGORY_PROPERTIES, "Hydroxyethylamine transition-state isostere score") \
    X(TS_Statine_Score, DESC_CATEGORY_PROPERTIES, "Statine beta-hydroxy-amide transition-state score") \
    X(AmideBond_Count, DESC_CATEGORY_COUNTS, "Total amide/lactam C(=O)-N bond count") \
    X(PeptideLink_Count, DESC_CATEGORY_COUNTS, "Peptidomimetic consecutive amide linkage count (d=3,4)") \
    X(Sp3_CH_Branch, DESC_CATEGORY_COUNTS, "Acyclic sp3 methine CH branch point count") \
    X(Sp3_Quat_Branch, DESC_CATEGORY_COUNTS, "Quaternary sp3 carbon branch point count") \
    X(CF_Gem_Count, DESC_CATEGORY_COUNTS, "Geminal di/tri-fluoro or chloro carbon count") \
    X(Macrocycle_MaxSize, DESC_CATEGORY_COUNTS, "Largest macrocycle ring size (>=9, else 0)") \
    X(StericCrowd_Mean, DESC_CATEGORY_STERIC, "Mean atomic steric crowding index") \
    /* 10. Field ATS & Cross-Lags (32) + GIN/WL (24) + PhDist/Chelate (14) */ \
    X(ATS_PhiI_1, DESC_CATEGORY_ELECTRONIC, "Taft inductive field autocorrelation lag 1") \
    X(ATS_PhiI_2, DESC_CATEGORY_ELECTRONIC, "Taft inductive field autocorrelation lag 2") \
    X(ATS_PhiI_3, DESC_CATEGORY_ELECTRONIC, "Taft inductive field autocorrelation lag 3") \
    X(ATS_PhiI_4, DESC_CATEGORY_ELECTRONIC, "Taft inductive field autocorrelation lag 4") \
    X(ATS_PhiI_5, DESC_CATEGORY_ELECTRONIC, "Taft inductive field autocorrelation lag 5") \
    X(ATS_PhiI_6, DESC_CATEGORY_ELECTRONIC, "Taft inductive field autocorrelation lag 6") \
    X(ATS_Q74_1, DESC_CATEGORY_ELECTRONIC, "pH-7.4 Boltzmann charge autocorrelation lag 1") \
    X(ATS_Q74_2, DESC_CATEGORY_ELECTRONIC, "pH-7.4 Boltzmann charge autocorrelation lag 2") \
    X(ATS_Q74_3, DESC_CATEGORY_ELECTRONIC, "pH-7.4 Boltzmann charge autocorrelation lag 3") \
    X(ATS_Q74_4, DESC_CATEGORY_ELECTRONIC, "pH-7.4 Boltzmann charge autocorrelation lag 4") \
    X(ATS_Q74_5, DESC_CATEGORY_ELECTRONIC, "pH-7.4 Boltzmann charge autocorrelation lag 5") \
    X(ATS_Q74_6, DESC_CATEGORY_ELECTRONIC, "pH-7.4 Boltzmann charge autocorrelation lag 6") \
    X(ATS_StericAcc_1, DESC_CATEGORY_STERIC, "Steric accessibility autocorrelation lag 1") \
    X(ATS_StericAcc_2, DESC_CATEGORY_STERIC, "Steric accessibility autocorrelation lag 2") \
    X(ATS_StericAcc_3, DESC_CATEGORY_STERIC, "Steric accessibility autocorrelation lag 3") \
    X(ATS_StericAcc_4, DESC_CATEGORY_STERIC, "Steric accessibility autocorrelation lag 4") \
    X(ATS_StericAcc_5, DESC_CATEGORY_STERIC, "Steric accessibility autocorrelation lag 5") \
    X(ATS_StericAcc_6, DESC_CATEGORY_STERIC, "Steric accessibility autocorrelation lag 6") \
    X(ATS_HB_1, DESC_CATEGORY_ELECTRONIC, "Modulated H-bond capacity autocorrelation lag 1") \
    X(ATS_HB_2, DESC_CATEGORY_ELECTRONIC, "Modulated H-bond capacity autocorrelation lag 2") \
    X(ATS_HB_3, DESC_CATEGORY_ELECTRONIC, "Modulated H-bond capacity autocorrelation lag 3") \
    X(ATS_HB_4, DESC_CATEGORY_ELECTRONIC, "Modulated H-bond capacity autocorrelation lag 4") \
    X(ATS_HB_5, DESC_CATEGORY_ELECTRONIC, "Modulated H-bond capacity autocorrelation lag 5") \
    X(ATS_HB_6, DESC_CATEGORY_ELECTRONIC, "Modulated H-bond capacity autocorrelation lag 6") \
    X(CrossLag_CrowdQ74_2, DESC_CATEGORY_ELECTRONIC, "Steric crowding x |q74| cross-correlation lag 2") \
    X(CrossLag_CrowdQ74_3, DESC_CATEGORY_ELECTRONIC, "Steric crowding x |q74| cross-correlation lag 3") \
    X(CrossLag_CrowdQ74_4, DESC_CATEGORY_ELECTRONIC, "Steric crowding x |q74| cross-correlation lag 4") \
    X(CrossLag_CrowdQ74_6, DESC_CATEGORY_ELECTRONIC, "Steric crowding x |q74| cross-correlation lag 6") \
    X(CrossLag_LogPHB_2, DESC_CATEGORY_PROPERTIES, "Crippen LogP x H-bond capacity cross-correlation lag 2") \
    X(CrossLag_LogPHB_3, DESC_CATEGORY_PROPERTIES, "Crippen LogP x H-bond capacity cross-correlation lag 3") \
    X(CrossLag_LogPHB_4, DESC_CATEGORY_PROPERTIES, "Crippen LogP x H-bond capacity cross-correlation lag 4") \
    X(CrossLag_LogPHB_6, DESC_CATEGORY_PROPERTIES, "Crippen LogP x H-bond capacity cross-correlation lag 6") \
    X(WL2_PhiI_Mean, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous inductive field mean") \
    X(WL2_PhiI_Max, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous inductive field max") \
    X(WL2_PhiI_Min, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous inductive field min") \
    X(WL2_PhiI_Std, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous inductive field std") \
    X(WL2_Q74_Mean, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous pH-7.4 charge mean") \
    X(WL2_Q74_Max, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous pH-7.4 charge max") \
    X(WL2_Q74_Min, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous pH-7.4 charge min") \
    X(WL2_Q74_Std, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous pH-7.4 charge std") \
    X(WL2_LogP_Mean, DESC_CATEGORY_PROPERTIES, "2-hop GIN/WL continuous Crippen LogP mean") \
    X(WL2_LogP_Max, DESC_CATEGORY_PROPERTIES, "2-hop GIN/WL continuous Crippen LogP max") \
    X(WL2_LogP_Min, DESC_CATEGORY_PROPERTIES, "2-hop GIN/WL continuous Crippen LogP min") \
    X(WL2_LogP_Std, DESC_CATEGORY_PROPERTIES, "2-hop GIN/WL continuous Crippen LogP std") \
    X(WL2_HBSign_Mean, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous signed H-bond polarity mean") \
    X(WL2_HBSign_Max, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous signed H-bond polarity max") \
    X(WL2_HBSign_Min, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous signed H-bond polarity min") \
    X(WL2_HBSign_Std, DESC_CATEGORY_ELECTRONIC, "2-hop GIN/WL continuous signed H-bond polarity std") \
    X(WL2_Crowd_Mean, DESC_CATEGORY_STERIC, "2-hop GIN/WL continuous steric crowding mean") \
    X(WL2_Crowd_Max, DESC_CATEGORY_STERIC, "2-hop GIN/WL continuous steric crowding max") \
    X(WL2_Crowd_Min, DESC_CATEGORY_STERIC, "2-hop GIN/WL continuous steric crowding min") \
    X(WL2_Crowd_Std, DESC_CATEGORY_STERIC, "2-hop GIN/WL continuous steric crowding std") \
    X(WL1_HBSign_Max, DESC_CATEGORY_ELECTRONIC, "1-hop GIN/WL continuous signed H-bond polarity max") \
    X(WL1_HBSign_Min, DESC_CATEGORY_ELECTRONIC, "1-hop GIN/WL continuous signed H-bond polarity min") \
    X(WL1_Crowd_Max, DESC_CATEGORY_STERIC, "1-hop GIN/WL continuous steric crowding max") \
    X(WL1_Crowd_Std, DESC_CATEGORY_STERIC, "1-hop GIN/WL continuous steric crowding std") \
    X(PhDist_BaseArom_Min, DESC_CATEGORY_STERIC, "Minimum topological distance between Base and Aromatic") \
    X(PhDist_BaseArom_Max, DESC_CATEGORY_STERIC, "Maximum topological distance between Base and Aromatic") \
    X(PhDist_BaseArom_Mean, DESC_CATEGORY_STERIC, "Mean topological distance between Base and Aromatic") \
    X(PhDist_BaseHBD_Min, DESC_CATEGORY_STERIC, "Minimum topological distance between Base and HBD") \
    X(PhDist_BaseHBD_Mean, DESC_CATEGORY_STERIC, "Mean topological distance between Base and HBD") \
    X(PhDist_BaseHBA_Min, DESC_CATEGORY_STERIC, "Minimum topological distance between Base and HBA") \
    X(PhDist_BaseHBA_Mean, DESC_CATEGORY_STERIC, "Mean topological distance between Base and HBA") \
    X(PhDist_HBDHBA_Min, DESC_CATEGORY_STERIC, "Minimum topological distance between HBD and HBA") \
    X(PhDist_HBDHBA_Max, DESC_CATEGORY_STERIC, "Maximum topological distance between HBD and HBA") \
    X(PhDist_AromArom_Max, DESC_CATEGORY_STERIC, "Maximum topological distance between Aromatic atoms") \
    X(AcidBase_Chelate, DESC_CATEGORY_ENERGETIC, "Intramolecular acid-base 5/6-membered chelation score") \
    X(PolarPair_d2, DESC_CATEGORY_COUNTS, "Count of N/O polar atom pairs at topological lag d=2") \
    X(PolarPair_d3, DESC_CATEGORY_COUNTS, "Count of N/O polar atom pairs at topological lag d=3") \
    X(PolarPair_d4, DESC_CATEGORY_COUNTS, "Count of N/O polar atom pairs at topological lag d=4") \
    /* 11. WL1_ATS (24) + ChemMotif (20) + GFT (18) + SubPair (24) */ \
    X(WL1_ATS_PhiI_d2, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood inductive field autocorrelation d=2") \
    X(WL1_ATS_PhiI_d3, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood inductive field autocorrelation d=3") \
    X(WL1_ATS_PhiI_d4, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood inductive field autocorrelation d=4") \
    X(WL1_ATS_PhiI_d5, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood inductive field autocorrelation d=5") \
    X(WL1_ATS_Q74_d2, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood pH-7.4 charge autocorrelation d=2") \
    X(WL1_ATS_Q74_d3, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood pH-7.4 charge autocorrelation d=3") \
    X(WL1_ATS_Q74_d4, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood pH-7.4 charge autocorrelation d=4") \
    X(WL1_ATS_Q74_d5, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood pH-7.4 charge autocorrelation d=5") \
    X(WL1_ATS_LogP_d2, DESC_CATEGORY_PROPERTIES, "1-hop neighborhood Crippen LogP autocorrelation d=2") \
    X(WL1_ATS_LogP_d3, DESC_CATEGORY_PROPERTIES, "1-hop neighborhood Crippen LogP autocorrelation d=3") \
    X(WL1_ATS_LogP_d4, DESC_CATEGORY_PROPERTIES, "1-hop neighborhood Crippen LogP autocorrelation d=4") \
    X(WL1_ATS_LogP_d5, DESC_CATEGORY_PROPERTIES, "1-hop neighborhood Crippen LogP autocorrelation d=5") \
    X(WL1_ATS_HB_d2, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood H-bond autocorrelation d=2") \
    X(WL1_ATS_HB_d3, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood H-bond autocorrelation d=3") \
    X(WL1_ATS_HB_d4, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood H-bond autocorrelation d=4") \
    X(WL1_ATS_HB_d5, DESC_CATEGORY_ELECTRONIC, "1-hop neighborhood H-bond autocorrelation d=5") \
    X(WL1_ATS_Crowd_d2, DESC_CATEGORY_STERIC, "1-hop neighborhood steric crowding autocorrelation d=2") \
    X(WL1_ATS_Crowd_d3, DESC_CATEGORY_STERIC, "1-hop neighborhood steric crowding autocorrelation d=3") \
    X(WL1_ATS_Crowd_d4, DESC_CATEGORY_STERIC, "1-hop neighborhood steric crowding autocorrelation d=4") \
    X(WL1_ATS_Crowd_d5, DESC_CATEGORY_STERIC, "1-hop neighborhood steric crowding autocorrelation d=5") \
    X(WL1_ATS_Arom_d2, DESC_CATEGORY_PROPERTIES, "1-hop neighborhood aromaticity autocorrelation d=2") \
    X(WL1_ATS_Arom_d3, DESC_CATEGORY_PROPERTIES, "1-hop neighborhood aromaticity autocorrelation d=3") \
    X(WL1_ATS_Arom_d4, DESC_CATEGORY_PROPERTIES, "1-hop neighborhood aromaticity autocorrelation d=4") \
    X(WL1_ATS_Arom_d5, DESC_CATEGORY_PROPERTIES, "1-hop neighborhood aromaticity autocorrelation d=5") \
    X(Motif_GemPolyO, DESC_CATEGORY_COUNTS, "Geminal poly-oxygen carbon (acetal/ketal/orthoester) count") \
    X(Motif_GemPolyN, DESC_CATEGORY_COUNTS, "Geminal poly-nitrogen carbon (urea/amidine/aminal) count") \
    X(Motif_VicDipCancel, DESC_CATEGORY_ELECTRONIC, "Geminal/vicinal O/F/Cl inductive dipole-cancellation sum") \
    X(Motif_BetaHetAmine, DESC_CATEGORY_ELECTRONIC, "Beta-heteroatom modulated basic amine score") \
    X(Motif_PolAlphaBranch, DESC_CATEGORY_STERIC, "Mean branching degree of neighbors of polar N/O atoms") \
    X(Motif_Ring2Ring_d1, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at lag d=1 (biaryl)") \
    X(Motif_Ring2Ring_d2, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at lag d=2") \
    X(Motif_Ring2Ring_d3, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at lag d=3") \
    X(Motif_Ring2Ring_d4, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at lag d=4") \
    X(Motif_RingHetFrac, DESC_CATEGORY_RATIOS, "Heteroatom fraction among ring atoms") \
    X(Motif_RingHetMax, DESC_CATEGORY_COUNTS, "Maximum heteroatom count in a single SSSR ring") \
    X(Motif_FusedAtomFrac, DESC_CATEGORY_RATIOS, "Fraction of ring atoms shared by >=2 rings") \
    X(Motif_AmideArom_d2, DESC_CATEGORY_COUNTS, "Amide-to-aromatic atom pairs at lag d=2") \
    X(Motif_AmideArom_d3, DESC_CATEGORY_COUNTS, "Amide-to-aromatic atom pairs at lag d=3") \
    X(Motif_AmideArom_d4, DESC_CATEGORY_COUNTS, "Amide-to-aromatic atom pairs at lag d=4") \
    X(Motif_AmideArom_d5, DESC_CATEGORY_COUNTS, "Amide-to-aromatic atom pairs at lag d=5") \
    X(Motif_AromAliph_d2, DESC_CATEGORY_COUNTS, "Aromatic-to-aliphatic-C atom pairs at lag d=2") \
    X(Motif_AromAliph_d3, DESC_CATEGORY_COUNTS, "Aromatic-to-aliphatic-C atom pairs at lag d=3") \
    X(Motif_AromAliph_d4, DESC_CATEGORY_COUNTS, "Aromatic-to-aliphatic-C atom pairs at lag d=4") \
    X(Motif_Sp3Bridge, DESC_CATEGORY_COUNTS, "Acyclic sp3 carbon bridge count (deg >= 2)") \
    X(GFT_Low_PhiI, DESC_CATEGORY_ELECTRONIC, "Chebyshev Graph-Fourier low-frequency energy: Phi_I") \
    X(GFT_Mid_PhiI, DESC_CATEGORY_ELECTRONIC, "Chebyshev Graph-Fourier mid-frequency energy: Phi_I") \
    X(GFT_High_PhiI, DESC_CATEGORY_ELECTRONIC, "Chebyshev Graph-Fourier high-frequency energy: Phi_I") \
    X(GFT_Low_Q74, DESC_CATEGORY_ELECTRONIC, "Chebyshev Graph-Fourier low-frequency energy: q74") \
    X(GFT_Mid_Q74, DESC_CATEGORY_ELECTRONIC, "Chebyshev Graph-Fourier mid-frequency energy: q74") \
    X(GFT_High_Q74, DESC_CATEGORY_ELECTRONIC, "Chebyshev Graph-Fourier high-frequency energy: q74") \
    X(GFT_Low_LogP, DESC_CATEGORY_PROPERTIES, "Chebyshev Graph-Fourier low-frequency energy: Crippen LogP") \
    X(GFT_Mid_LogP, DESC_CATEGORY_PROPERTIES, "Chebyshev Graph-Fourier mid-frequency energy: Crippen LogP") \
    X(GFT_High_LogP, DESC_CATEGORY_PROPERTIES, "Chebyshev Graph-Fourier high-frequency energy: Crippen LogP") \
    X(GFT_Low_HB, DESC_CATEGORY_ELECTRONIC, "Chebyshev Graph-Fourier low-frequency energy: H-bond") \
    X(GFT_Mid_HB, DESC_CATEGORY_ELECTRONIC, "Chebyshev Graph-Fourier mid-frequency energy: H-bond") \
    X(GFT_High_HB, DESC_CATEGORY_ELECTRONIC, "Chebyshev Graph-Fourier high-frequency energy: H-bond") \
    X(GFT_Low_StericAcc, DESC_CATEGORY_STERIC, "Chebyshev Graph-Fourier low-frequency energy: StericAcc") \
    X(GFT_Mid_StericAcc, DESC_CATEGORY_STERIC, "Chebyshev Graph-Fourier mid-frequency energy: StericAcc") \
    X(GFT_High_StericAcc, DESC_CATEGORY_STERIC, "Chebyshev Graph-Fourier high-frequency energy: StericAcc") \
    X(GFT_Low_VdWVol, DESC_CATEGORY_STERIC, "Chebyshev Graph-Fourier low-frequency energy: VdW volume") \
    X(GFT_Mid_VdWVol, DESC_CATEGORY_STERIC, "Chebyshev Graph-Fourier mid-frequency energy: VdW volume") \
    X(GFT_High_VdWVol, DESC_CATEGORY_STERIC, "Chebyshev Graph-Fourier high-frequency energy: VdW volume") \
    X(SubPair_T0T0_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AliphC-AliphC d=3") \
    X(SubPair_T0T1_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AliphC-AromC d=3") \
    X(SubPair_T1T1_d4, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AromC-AromC d=4") \
    X(SubPair_T1T1_d6, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AromC-AromC d=6") \
    X(SubPair_T0T3_d2, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AliphC-BaseN d=2") \
    X(SubPair_T0T3_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AliphC-BaseN d=3") \
    X(SubPair_T1T3_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AromC-BaseN d=3") \
    X(SubPair_T1T3_d5, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AromC-BaseN d=5") \
    X(SubPair_T3T6_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: BaseN-OH/EtherO d=3") \
    X(SubPair_T4T5_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AmideN-OxoO d=3") \
    X(SubPair_T4T5_d4, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AmideN-OxoO d=4") \
    X(SubPair_T4T1_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AmideN-AromC d=3") \
    X(SubPair_T5T1_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: OxoO-AromC d=3") \
    X(SubPair_T6T6_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: OH/EtherO-OH/EtherO d=3") \
    X(SubPair_T5T6_d2, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: OxoO-OH/EtherO d=2") \
    X(SubPair_T5T6_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: OxoO-OH/EtherO d=3") \
    X(SubPair_T7T1_d2, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: Hal/S-AromC d=2") \
    X(SubPair_T7T3_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: Hal/S-BaseN d=3") \
    X(SubPair_T7T5_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: Hal/S-OxoO d=3") \
    X(SubPair_T7T6_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: Hal/S-OH/EtherO d=3") \
    X(SubPair_T2T1_d2, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: PolarC-AromC d=2") \
    X(SubPair_T2T3_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: PolarC-BaseN d=3") \
    X(SubPair_T2T4_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: PolarC-AmideN d=3") \
    X(SubPair_T0T5_d3, DESC_CATEGORY_PROPERTIES, "Steric-weighted typed pair kernel: AliphC-OxoO d=3") \
    /* 12. TopoTorsion (32) + AngleTriplets (16) + Vol/Crowd Shells (14) */ \
    X(TopoTorsion_00, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Csp3-Csp3-Csp3-Csp3") \
    X(TopoTorsion_01, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Car-Car-Car") \
    X(TopoTorsion_02, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Car-Car-Hal/S") \
    X(TopoTorsion_03, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Car-Csp3-Csp3") \
    X(TopoTorsion_04, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Csp3-Csp3-Car") \
    X(TopoTorsion_05, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Car-C(=O)-O=") \
    X(TopoTorsion_06, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Car-C(=O)-Nam") \
    X(TopoTorsion_07, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-C(=O)-Nam-Csp3") \
    X(TopoTorsion_08, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-C(=O)-Nam-Car") \
    X(TopoTorsion_09, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Car-Nam-C(=O)") \
    X(TopoTorsion_10, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: O=C-Nam-Csp3") \
    X(TopoTorsion_11, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: O=C-Nam-Car") \
    X(TopoTorsion_12, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Csp3-C(=O)-Nam-Csp3") \
    X(TopoTorsion_13, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Nam-Csp3-C(=O)-O= (alpha-amino)") \
    X(TopoTorsion_14, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Nam-Csp3-C(=O)-Nam (dipeptide)") \
    X(TopoTorsion_15, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: O-Csp3-Csp3-Nbas (aminoalcohol)") \
    X(TopoTorsion_16, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: O-Csp3-Csp3-Nam (serinyl)") \
    X(TopoTorsion_17, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: O-Csp3-Csp3-O (1,2-diol/glycol)") \
    X(TopoTorsion_18, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: O-Csp3-Csp3-C(=O) (statine)") \
    X(TopoTorsion_19, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Nbas-Csp3-Csp3-Car (phenethyl)") \
    X(TopoTorsion_20, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Nbas-Csp3-Csp3-Csp3") \
    X(TopoTorsion_21, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Nbas-Csp3-Csp3-Nbas") \
    X(TopoTorsion_22, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Car-O-Csp3 (anisole)") \
    X(TopoTorsion_23, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Csp3-O-Csp3 (benzylether)") \
    X(TopoTorsion_24, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Csp3-O-Csp3-Csp3 (aliph ether)") \
    X(TopoTorsion_25, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: O-C(=O)-Csp3-Csp3") \
    X(TopoTorsion_26, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: O=C-O-Csp3 (ester)") \
    X(TopoTorsion_27, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Nam-C(=O)-Nam-Csp3 (urea/lactam)") \
    X(TopoTorsion_28, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Car-Car-Nam-Car") \
    X(TopoTorsion_29, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Nam-Car-Car-Nam (diazine/purine)") \
    X(TopoTorsion_30, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Hal/S-Csp3-Csp3-Nbas") \
    X(TopoTorsion_31, DESC_CATEGORY_COUNTS, "4-atom chemical torsion: Hal/S-Csp3-Csp3-O") \
    X(Triplet_CyclicAmidine, DESC_CATEGORY_COUNTS, "Cyclic amidine / aminoimidazolinone warhead count") \
    X(Triplet_AcycAmidine, DESC_CATEGORY_COUNTS, "Acyclic amidine / guanidine count") \
    X(Triplet_BaseAlphaBr, DESC_CATEGORY_COUNTS, "Alpha-branched basic amine count (deg>=3)") \
    X(Triplet_BaseAlphaQuat, DESC_CATEGORY_COUNTS, "Alpha-quaternary basic amine count (deg==4)") \
    X(Triplet_HEA_Bridge, DESC_CATEGORY_COUNTS, "Hydroxyethylamine C(OH)-C-Nbas bridge count") \
    X(Triplet_Statine_Bridge, DESC_CATEGORY_COUNTS, "Statine C(OH)-C-C(=O) bridge count") \
    X(Triplet_Sulfonamide, DESC_CATEGORY_COUNTS, "Sulfonamide S(=O)2-N count") \
    X(Triplet_SecAmide, DESC_CATEGORY_COUNTS, "Secondary amide/lactam NH count") \
    X(Triplet_TertAmide, DESC_CATEGORY_COUNTS, "Tertiary amide N count") \
    X(Triplet_UreaCarbamate, DESC_CATEGORY_COUNTS, "Urea or carbamate carbonyl count") \
    X(Triplet_ArylF_CF3, DESC_CATEGORY_COUNTS, "Aryl-F or gem-fluoro fluorine count") \
    X(Triplet_ArOrthoSub, DESC_CATEGORY_COUNTS, "Ortho-disubstituted 6-membered aromatic ring pair count") \
    X(Triplet_ArMetaSub, DESC_CATEGORY_COUNTS, "Meta-disubstituted 6-membered aromatic ring pair count") \
    X(Triplet_ArParaSub, DESC_CATEGORY_COUNTS, "Para-disubstituted 6-membered aromatic ring pair count") \
    X(Triplet_AliphRingN, DESC_CATEGORY_COUNTS, "Aliphatic ring basic N (piperidine/piperazine/etc.) count") \
    X(Triplet_HeteroArRing, DESC_CATEGORY_COUNTS, "Weighted heteroaromatic 5/6-membered ring count") \
    X(VolShell_Norm_d2, DESC_CATEGORY_STERIC, "Size-normalized VdW-volume pair density at lag d=2") \
    X(VolShell_Norm_d3, DESC_CATEGORY_STERIC, "Size-normalized VdW-volume pair density at lag d=3") \
    X(VolShell_Norm_d4, DESC_CATEGORY_STERIC, "Size-normalized VdW-volume pair density at lag d=4") \
    X(VolShell_Norm_d5, DESC_CATEGORY_STERIC, "Size-normalized VdW-volume pair density at lag d=5") \
    X(VolShell_Norm_d6, DESC_CATEGORY_STERIC, "Size-normalized VdW-volume pair density at lag d=6") \
    X(VolShell_Norm_d7, DESC_CATEGORY_STERIC, "Size-normalized VdW-volume pair density at lag d=7") \
    X(VolShell_Norm_d8, DESC_CATEGORY_STERIC, "Size-normalized VdW-volume pair density at lag d=8") \
    X(CrowdShell_Norm_d2, DESC_CATEGORY_STERIC, "Size-normalized steric-crowding pair density at lag d=2") \
    X(CrowdShell_Norm_d3, DESC_CATEGORY_STERIC, "Size-normalized steric-crowding pair density at lag d=3") \
    X(CrowdShell_Norm_d4, DESC_CATEGORY_STERIC, "Size-normalized steric-crowding pair density at lag d=4") \
    X(CrowdShell_Norm_d5, DESC_CATEGORY_STERIC, "Size-normalized steric-crowding pair density at lag d=5") \
    X(CrowdShell_Norm_d6, DESC_CATEGORY_STERIC, "Size-normalized steric-crowding pair density at lag d=6") \
    X(CrowdShell_Norm_d7, DESC_CATEGORY_STERIC, "Size-normalized steric-crowding pair density at lag d=7") \
    X(CrowdShell_Norm_d8, DESC_CATEGORY_STERIC, "Size-normalized steric-crowding pair density at lag d=8")

#define DEFINE_QO_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QO_##key, value); \
}
QSAR_ORIG_LIST(DEFINE_QO_FN)

void descriptors_register_qsar_orig(void) {
#define DEFINE_QO_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_ORIG_LIST(DEFINE_QO_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_ORIG_DESCRIPTORS,
                   "Missing QSAR original descriptor definition");
    for (int i = 0; i < NUM_QSAR_ORIG_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
