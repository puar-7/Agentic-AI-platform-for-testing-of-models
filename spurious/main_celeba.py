import os
import cv2
import numpy as np
import torch
from face_models import MultiFaceEmbedding
from rise import RISE
from gradcam import GradCAM
from occlusion import OcclusionSensitivity
from ep import ExtremalPerturbation
from similaritywrapper import SimilarityWrapper
from utils import load_image, normalize_map, overlay_heatmap, overlay_mask, generate_horizontal_occlusion
from faithfulness import evaluate_faithfulness
from localization import localization_report
import pandas as pd
import pickle
from masks_celeba import FaceRegionExtractor
from robustness import StabilityEvaluator #evaluate_robustness
from reliability import ReliabilityEvaluator
from counterfactual import CounterfactualSensitivityEvaluator
import json
import pandas as pd
import time
os.makedirs("outputs/celeba/rise_maps", exist_ok=True)
os.makedirs("outputs/celeba/rise_overlays", exist_ok=True)
os.makedirs("outputs/celeba/gradcam_maps", exist_ok=True)
os.makedirs("outputs/celeba/gradcam_overlays", exist_ok=True)
os.makedirs("outputs/celeba/occlusion_maps", exist_ok=True)
os.makedirs("outputs/celeba/occlusion_overlays", exist_ok=True)
os.makedirs("outputs/celeba/ep_masks", exist_ok=True)
os.makedirs("outputs/celeba/ep_overlays", exist_ok=True)
os.makedirs("outputs/celeba/results_all", exist_ok=True)
os.makedirs("outputs/celeba/counterfactual", exist_ok=True)

MODELS = ['arcface','vggface','facenet','vitface']#,'arcface_resnet','vitface']
CAUSAL = ['face']#,'mouth','eyes']#'left_eye','right_eye','mouth','jawline']
SPURIOUS = ['cloth_mask','glasses','hair','beard','scarf','monkey_cap']

DATASET = '/home/datasets/celeba/img_align_celeba'
dirs = os.listdir(DATASET)

mappings = {'Beard':['beard'],
            'Eyeglasses':['glasses'],
            'Hair_Type':['hair'],
            'Mustache':['beard']
            }

save_results = []
df = pd.read_csv('celeba_balanced_pairs.csv')
def compute_metrics(sim_fn, explainer, img, attribution, region_masks, spurious, image_id):
    print("In metrics", spurious)
    metrics = {}
    metrics['counterfactual'] = CounterfactualSensitivityEvaluator(sim_fn, explainer).evaluate_all_regions(img, region_masks, CAUSAL, spurious, save_root = "outputs/celeba/counterfactual", image_id = image_id)#SPURIOUS)
    print(metrics['counterfactual'])
    #metrics['reliability'] = ReliabilityEvaluator(explainer, img, region_masks).evaluate_all_regions(CAUSAL,spurious)#,SPURIOUS)
    #print(metrics['reliability'])
    metrics['localization'] = localization_report(attribution, region_masks,CAUSAL,spurious,topk=0.1)#SPURIOUS,topk=0.1)
    print(metrics['localization'])
    metrics['faithfulness'] = evaluate_faithfulness(sim_fn, img, attribution)#, region_masks, CAUSAL, spurious,perturb_mode="zero")#SPURIOUS, perturb_mode="zero")
    print(metrics['faithfulness'])
    #metrics['robustness'] = evaluate_robustness(sim_fn, explainer, img, region_masks,CAUSAL, spurious)#SPURIOUS)
    #print(metrics['robustness'])
    metrics['stability'] = StabilityEvaluator(explainer, img, region_masks).evaluate_all_regions(CAUSAL,spurious)
    print(metrics['stability'])
    print('-----------------\n',metrics,'\n-------------')
    return metrics



for i, row in df.iterrows():
    start = time.time()
    try:
    #if True:
        #if i<56:
        #    continue
        image1_path = os.path.join(DATASET,row.img_A)
        image2_path = os.path.join(DATASET,row.img_B)
        print(f"Image 1 {image1_path}, Image 2 {image2_path}")
        img1, _ = load_image(image1_path)
        img2, _ = load_image(image2_path)
        
        attribute = row.attribute
        spurious = mappings[attribute]
        if attribute=='Eyeglasses':# or attribute=='Beard':
            continue
        multiface = MultiFaceEmbedding()
        for model_name in MODELS:
            model = multiface.models[model_name]
            tag = f"{i}_{model_name}_{attribute}_{image1_path.split('/')[-1].split('.')[0]}_{image2_path.split('/')[-1].split('.')[0]}"
            print(f"{tag}")
            
            # Causal vs Spurious Masks
            extractor = FaceRegionExtractor(model_path='face_landmarker.task')#, visualize=True)
            landmarks = extractor.get_landmarks(img1)
            #extractor._show_keypoints(img1, landmarks)
            if landmarks is None:
                raise ValueError("No face detected")
            masks = extractor.extract_regions(img1, landmarks)
            
            #Cosine Similairty
            sim_fn = SimilarityWrapper(multiface, img1, model_name)
            score = sim_fn(img1)
            print(f"Cosine similarity {score}")

            # RISE
            rise = RISE(sim_fn)
            rise_sal = normalize_map(rise.explain(img2))
            np.save(f"outputs/celeba/rise_maps/{tag}.npy", rise_sal.numpy())
            cv2.imwrite(
                f"outputs/celeba/rise_overlays/{tag}.jpg",
                overlay_heatmap(img2, rise_sal)[:, :, ::-1]
            )

            #GradCAM
            '''gradcam = GradCAM(model,sim_fn)
            gradcam_sal = normalize_map(gradcam.explain(img1))
            np.save(f"outputs/gradcam_maps/{tag}.npy", gradcam.numpy())
            cv2.imwrite(
                f"outputs/gradcam_overlays/{tag}.jpg",
                overlay_heatmap(img1, gradcam_sal)[:, :, ::-1]
            )'''

            #Occlusion
            occlusion = OcclusionSensitivity(sim_fn)
            occ_sal = normalize_map(occlusion.explain(img2))
            np.save(f"outputs/celeba/occlusion_maps/{tag}.npy", occ_sal)#.numpy())
            cv2.imwrite(
                f"outputs/celeba/occlusion_overlays/{tag}.jpg",
                overlay_heatmap(img2, occ_sal)[:, :, ::-1]
            )
            
            #Extremal Perturbations
            '''ep = ExtremalPerturbation(sim_fn)
            ep_sal = normalize_map(ep.explain(img1))
            np.save(f"outputs/celeba/ep_masks/{tag}.npy", ep_sal)#.numpy())
            cv2.imwrite(
                f"outputs/celeba/ep_overlays/{tag}.jpg",
                overlay_mask(img1, ep_sal)[:, :, ::-1]
            )'''

            # Causal vs Spurious Masks
            '''extractor = FaceRegionExtractor(model_path='face_landmarker.task', visualize=False)
            landmarks = extractor.get_fixed_masks(img1)#get_landmarks(img1)
            if landmarks is None:
                raise ValueError("No face detected")
            masks = extractor.extract_regions(img1, landmarks)'''

            metrics = {}
            metrics['cosine_similarity'] = score
            metrics['RISE'] = compute_metrics(sim_fn, rise, img2, rise_sal, masks, spurious, tag)
            metrics['Occlusion'] = compute_metrics(sim_fn, occlusion, img2, occ_sal, masks, spurious, tag)
            #metrics['GradCAM'] = compute_metrics(sim_fn, gradcam, img1, gradcam_sal, masks)
            #metrics['EP'] = compute_metrics(sim_fn, ep, img1, ep_sal, masks)

            with open(f'outputs/celeba/results_all/{tag}.pkl', 'wb') as f:
                pickle.dump(metrics, f) # Saves as binary
            
            

            '''
            metrics_faithful = compute_faithfulness(sim_fn, img1, rise_sal)
            print(f"Faithfulness metrics {metrics_faithful}")
            rob_metrics = compute_robustness_with_horizontal_cf(sim_fn, img1, rise_sal)
            print(f"Robustness metric {rob_metrics}")
            cf_imgs = generate_horizontal_occlusion(img1)
            cf_sals = [rise.explain(cf) for cf in cf_imgs]
            loc_metrics = compute_localization_metrics(rise_sal, img1, cf_sals)
            print(f"Localization metrics {loc_metrics}")
            # EP
            #ep = ExtremalPerturbation(sim_fn)
            #mask = ep.explain(img1)
            ep_mask = (rise_sal >= torch.quantile(rise_sal, 0.9)).float()
            reliability_metrics = compute_reliability_with_ep(sim_fn, img1, rise_sal, ep_mask)
            print(f"Reliability Metrics {reliability_metrics}")
            img_np = cv2.imread(image1_path)[:, :, ::-1]  # BGR to RGB
            img_tensor = torch.tensor(img_np.transpose(2,0,1)/255.0).float()
            H, W, _ = img_np.shape

            # Get landmarks from MediaPipe detector
            landmarks, H, W = get_landmarks(image1_path)
            # Generate concept masks
            concept_masks = generate_concept_masks_mp(img_tensor, landmarks, H, W)

            cf_metrics = compute_counterfactual_metrics(sim_fn, img1, rise_sal, concept_masks=concept_masks)
            print(f"Counterfactual Metrics {cf_metrics}")
            merged_scores = {**metrics_faithful, **rob_metrics, **reliability_metrics, **loc_metrics, **cf_metrics}
            merged_scores['cosine_similarity'] = score
            merged_scores['model_name'] = model_name
            merged_scores['dataset'] = row.dataset
            merged_scores['attack_type'] = row.attack_type
            merged_scores['img1'] = row.img1
            merged_scores['img2'] = row.img2
            print(f"{merged_scores}")
            with open(f'outputs/results/{tag}.pkl', 'wb') as f:
                pickle.dump(merged_scores, f) # Saves as binary
            np.save(f"outputs/ep_masks/{tag}.npy", ep_mask.numpy())
            cv2.imwrite(
                f"outputs/ep_overlays/{tag}.jpg",
                overlay_mask(img1, ep_mask)[:, :, ::-1]
            )'''
        end = time.time()
        print(f"Time taken {end-start}")
    except Exception as e:
        print(f"For image {i}, error {e}")

'''

    {
        'counterfactual':{'PerRegionMetrics': {'hair': {'RegionDropSensitivity': 0.009556770324707031, 'RegionKeepSensitivity': -0.22278597950935364, 'FractionalChangeInOutput': 0.010857724649138306, 'AttributionSimilarity': tensor(0.9983), 'AttributionMassShift': tensor(0.0043)}, 'scarf': {'RegionDropSensitivity': -0.006662607192993164, 'RegionKeepSensitivity': -0.14989614486694336, 'FractionalChangeInOutput': -0.007569581761305508, 'AttributionSimilarity': tensor(0.9965), 'AttributionMassShift': tensor(0.0041)}, 'glasses': {'RegionDropSensitivity': 0.19088232517242432, 'RegionKeepSensitivity': -0.2912306487560272, 'FractionalChangeInOutput': 0.21686695993429142, 'AttributionSimilarity': tensor(0.7765), 'AttributionMassShift': tensor(0.0715)}, 'cloth_mask': {'RegionDropSensitivity': 0.5730043053627014, 'RegionKeepSensitivity': 0.26136329770088196, 'FractionalChangeInOutput': 0.6510068526303839, 'AttributionSimilarity': tensor(0.8987), 'AttributionMassShift': tensor(0.2104)}, 'beard': {'RegionDropSensitivity': 0.15503442287445068, 'RegionKeepSensitivity': -0.10335852205753326, 'FractionalChangeInOutput': 0.17613911578025268, 'AttributionSimilarity': tensor(0.9506), 'AttributionMassShift': tensor(0.0725)}, 'face': {'RegionDropSensitivity': 1.0819111764431, 'RegionKeepSensitivity': 0.8684790134429932, 'FractionalChangeInOutput': 1.2291907464046525, 'AttributionSimilarity': tensor(0.7434), 'AttributionMassShift': tensor(0.4069)}, 'mouth': {'RegionDropSensitivity': 0.3776214122772217, 'RegionKeepSensitivity': -0.01818167045712471, 'FractionalChangeInOutput': 0.4290266666265729, 'AttributionSimilarity': tensor(0.9109), 'AttributionMassShift': tensor(0.0498)}, 'monkey_cap': {'RegionDropSensitivity': 0.14067065715789795, 'RegionKeepSensitivity': -0.029433859512209892, 'FractionalChangeInOutput': 0.15982002389291644, 'AttributionSimilarity': tensor(0.9044), 'AttributionMassShift': tensor(0.1456)}, 'eyes': {'RegionDropSensitivity': 0.051004648208618164, 'RegionKeepSensitivity': -0.2721813917160034, 'FractionalChangeInOutput': 0.057947863897453065, 'AttributionSimilarity': tensor(0.8400), 'AttributionMassShift': tensor(0.0183)}}, 'ConsolidatedScores': {'MeanCausalRegionDropSensitivity': tensor(1.0819), 'MeanSpuriousRegionDropSensitivity': tensor(0.1407), 'CausalVsSpuriousGapRegionDropSensitivity': tensor(0.9412)}},
        'localization':{'hair': {'pointing_game': 0, 'relevance_mass': tensor(0.0559), 'topk_intersection': tensor(0.), 'focus': tensor(7.1443e-05), 'localization_error': tensor(0.9441)}, 'scarf': {'pointing_game': 0, 'relevance_mass': tensor(0.0544), 'topk_intersection': tensor(0.), 'focus': tensor(6.2563e-05), 'localization_error': tensor(0.9456)}, 'glasses': {'pointing_game': 0, 'relevance_mass': tensor(0.1067), 'topk_intersection': tensor(0.3219), 'focus': tensor(9.7575e-05), 'localization_error': tensor(0.8933)}, 'cloth_mask': {'pointing_game': 0, 'relevance_mass': tensor(0.2959), 'topk_intersection': tensor(0.3438), 'focus': tensor(8.2960e-05), 'localization_error': tensor(0.7041)}, 'beard': {'pointing_game': 0, 'relevance_mass': tensor(0.1381), 'topk_intersection': tensor(0.1594), 'focus': tensor(7.0022e-05), 'localization_error': tensor(0.8619)}, 'face': {'pointing_game': 1, 'relevance_mass': tensor(0.7100), 'topk_intersection': tensor(1.), 'focus': tensor(8.7757e-05), 'localization_error': tensor(0.2900)}, 'mouth': {'pointing_game': 0, 'relevance_mass': tensor(0.1188), 'topk_intersection': tensor(0.1219), 'focus': tensor(9.1606e-05), 'localization_error': tensor(0.8812)}, 'monkey_cap': {'pointing_game': 0, 'relevance_mass': tensor(0.3210), 'topk_intersection': tensor(0.3750), 'focus': tensor(8.1988e-05), 'localization_error': tensor(0.6790)}, 'eyes': {'pointing_game': 0, 'relevance_mass': tensor(0.0258), 'topk_intersection': tensor(0.0570), 'focus': tensor(5.5353e-05), 'localization_error': tensor(0.9742)}, 'ranking': {'face': 0.7100420594215393, 'monkey_cap': 0.32098281383514404, 'cloth_mask': 0.29591846466064453, 'beard': 0.13808247447013855, 'mouth': 0.11881253868341446, 'glasses': 0.10674746334552765, 'hair': 0.055940039455890656, 'scarf': 0.05443006381392479, 'eyes': 0.025794625282287598}, 'causal_spurious_ratio': tensor(2.2121), 'causal_mass': tensor(0.7100), 'spurious_mass': tensor(0.3210)},
        'robustness':{'per_region_metrics': {'hair': {'local_lipschitz': tensor(1.9315), 'max_sensitivity': tensor(0.0642), 'avg_sensitivity': tensor(0.0019), 'consistency': tensor(1.0000), 'relative_input_stability': tensor(0.0138), 'relative_representation_stability': tensor(0.0003), 'relative_output_stability': tensor(0.1644)}, 'scarf': {'local_lipschitz': tensor(1.2146), 'max_sensitivity': tensor(0.0431), 'avg_sensitivity': tensor(0.0014), 'consistency': tensor(0.9999), 'relative_input_stability': tensor(0.0092), 'relative_representation_stability': tensor(0.0002), 'relative_output_stability': tensor(0.1202)}, 'glasses': {'local_lipschitz': tensor(3.2039), 'max_sensitivity': tensor(0.2628), 'avg_sensitivity': tensor(0.0033), 'consistency': tensor(1.0000), 'relative_input_stability': tensor(0.0234), 'relative_representation_stability': tensor(0.0004), 'relative_output_stability': tensor(0.1490)}, 'cloth_mask': {'local_lipschitz': tensor(9.8006), 'max_sensitivity': tensor(0.2540), 'avg_sensitivity': tensor(0.0103), 'consistency': tensor(0.9961), 'relative_input_stability': tensor(0.0719), 'relative_representation_stability': tensor(0.0011), 'relative_output_stability': tensor(0.1669)}, 'beard': {'local_lipschitz': tensor(4.8248), 'max_sensitivity': tensor(0.2074), 'avg_sensitivity': tensor(0.0051), 'consistency': tensor(0.9991), 'relative_input_stability': tensor(0.0355), 'relative_representation_stability': tensor(0.0005), 'relative_output_stability': tensor(0.1764)}, 'face': {'local_lipschitz': tensor(20.3064), 'max_sensitivity': tensor(0.2628), 'avg_sensitivity': tensor(0.0217), 'consistency': tensor(0.9659), 'relative_input_stability': tensor(0.1504), 'relative_representation_stability': tensor(0.0028), 'relative_output_stability': tensor(0.1470)}, 'mouth': {'local_lipschitz': tensor(4.2121), 'max_sensitivity': tensor(0.2540), 'avg_sensitivity': tensor(0.0043), 'consistency': tensor(0.9998), 'relative_input_stability': tensor(0.0306), 'relative_representation_stability': tensor(0.0006), 'relative_output_stability': tensor(0.1745)}, 'monkey_cap': {'local_lipschitz': tensor(10.0595), 'max_sensitivity': tensor(0.2628), 'avg_sensitivity': tensor(0.0104), 'consistency': tensor(0.9958), 'relative_input_stability': tensor(0.0734), 'relative_representation_stability': tensor(0.0013), 'relative_output_stability': tensor(0.1551)}, 'eyes': {'local_lipschitz': tensor(0.9264), 'max_sensitivity': tensor(0.1075), 'avg_sensitivity': tensor(0.0009), 'consistency': tensor(0.9999), 'relative_input_stability': tensor(0.0066), 'relative_representation_stability': tensor(0.0002), 'relative_output_stability': tensor(0.1668)}}, 'consolidated_scores': {'hair': 0.4537163, 'scarf': 0.3412239, 'glasses': 0.6632609, 'cloth_mask': 1.6144055, 'beard': 0.8926803, 'face': 3.122464, 'mouth': 0.810845, 'monkey_cap': 1.6511995, 'eyes': 0.31546336}, 'causal_score': 3.122464, 'spurious_score': 1.6511995, 'causal_vs_spurious_gap': 1.4712645},
        'faithfulness':{'per_region_metrics': {'hair': {'faithfulness_correlation': -0.5934065934065933, 'region_drop': 0.010578393936157227, 'selectivity': 0.00021556833972080918, 'sensitivity_n': 0.00824892520904541, 'sufficiency': -0.2266995757818222, 'infidelity': 0.3158872425556183, 'deletion_curve': tensor([0.8719, 0.8719, 0.8739, 0.8698, 0.8696, 0.8696, 0.8694, 0.8694, 0.8689,
        0.8744, 0.8744, 0.8745, 0.8745, 0.8726, 0.8734, 0.8734, 0.8737, 0.8714,
        0.8706, 0.8706]), 'insertion_curve': tensor([-0.2317, -0.2317, -0.2223, -0.2248, -0.2267, -0.2267, -0.2268, -0.2268,
        -0.2268, -0.2196, -0.2196, -0.2240, -0.2240, -0.2231, -0.2251, -0.2251,
        -0.2253, -0.2215, -0.2228, -0.2228])}, 'scarf': {'faithfulness_correlation': 0.7858439201451906, 'region_drop': 0.002804875373840332, 'selectivity': 5.8175048925292614e-05, 'sensitivity_n': 0.004298567771911621, 'sufficiency': -0.16456905007362366, 'infidelity': 0.2708768844604492, 'deletion_curve': tensor([0.8759, 0.8759, 0.8758, 0.8771, 0.8774, 0.8774, 0.8773, 0.8774, 0.8774,
        0.8775, 0.8793, 0.8791, 0.8806, 0.8806, 0.8817, 0.8849, 0.8849, 0.8840,
        0.8902, 0.8868]), 'insertion_curve': tensor([-0.2072, -0.2072, -0.1985, -0.1834, -0.1646, -0.1646, -0.1645, -0.1649,
        -0.1649, -0.1650, -0.1634, -0.1631, -0.1557, -0.1557, -0.1543, -0.1536,
        -0.1536, -0.1529, -0.1505, -0.1499])}, 'glasses': {'faithfulness_correlation': -0.8594594594594593, 'region_drop': 0.18139886856079102, 'selectivity': 0.0011751944165188787, 'sensitivity_n': 0.14294499158859253, 'sufficiency': -0.14882002770900726, 'infidelity': 0.6121212244033813, 'deletion_curve': tensor([0.7740, 0.7372, 0.6961, 0.7214, 0.7084, 0.6988, 0.6921, 0.6757, 0.6950,
        0.6616, 0.6802, 0.6895, 0.7117, 0.6626, 0.6795, 0.7126, 0.7177, 0.6963,
        0.6893, 0.6893]), 'insertion_curve': tensor([-0.2241, -0.2126, -0.1709, -0.1177, -0.1700, -0.1488, -0.1606, -0.1897,
        -0.2216, -0.2322, -0.1892, -0.1666, -0.1436, -0.1751, -0.1758, -0.2330,
        -0.2498, -0.3010, -0.2912, -0.2912])}, 'cloth_mask': {'faithfulness_correlation': -0.8607142857142854, 'region_drop': 0.14378714561462402, 'selectivity': 0.0003825581520107446, 'sensitivity_n': 0.17820632457733154, 'sufficiency': 0.11555713415145874, 'infidelity': 3.482905149459839, 'deletion_curve': tensor([0.7713, 0.7020, 0.7187, 0.6869, 0.6947, 0.7364, 0.6848, 0.5470, 0.5731,
        0.5307, 0.5134, 0.4025, 0.4215, 0.4058, 0.4004, 0.4002, 0.3848, 0.3650,
        0.3630, 0.3072]), 'insertion_curve': tensor([-0.0203,  0.0259, -0.0588,  0.0294,  0.0037,  0.1156,  0.1325,  0.1042,
         0.4001,  0.4275,  0.4339,  0.3811,  0.3864,  0.2985,  0.2372,  0.2261,
         0.2370,  0.1298,  0.1987,  0.2614])}, 'beard': {'faithfulness_correlation': -0.9285714285714284, 'region_drop': 0.0842556357383728, 'selectivity': 0.0005364053257811109, 'sensitivity_n': 0.05910724401473999, 'sufficiency': -0.1112455427646637, 'infidelity': 0.5187453627586365, 'deletion_curve': tensor([0.8269, 0.8211, 0.8313, 0.8238, 0.7976, 0.7959, 0.7925, 0.7730, 0.7474,
        0.7507, 0.7541, 0.7563, 0.7561, 0.7514, 0.7453, 0.7492, 0.7472, 0.7448,
        0.7363, 0.7251]), 'insertion_curve': tensor([-0.1945, -0.1947, -0.1536, -0.1677, -0.1571, -0.1112, -0.1197, -0.1083,
        -0.0680, -0.0679, -0.0685, -0.0880, -0.0954, -0.0889, -0.0789, -0.1128,
        -0.1114, -0.1192, -0.1253, -0.1034])}, 'face': {'faithfulness_correlation': -0.8999999999999999, 'region_drop': 0.5263506472110748, 'selectivity': 0.0005560527348392459, 'sensitivity_n': 0.48086196184158325, 'sufficiency': 0.5200746059417725, 'infidelity': 9.905303001403809, 'deletion_curve': tensor([ 0.6387,  0.3993,  0.3452,  0.2408,  0.4284,  0.3538,  0.0420,  0.1374,
        -0.0965,  0.0314,  0.0231,  0.0650,  0.0198, -0.1262, -0.0315, -0.0223,
         0.0072,  0.0473, -0.1084, -0.2017]), 'insertion_curve': tensor([-0.1023, -0.0968,  0.0392,  0.2523,  0.3749,  0.5201,  0.5544,  0.5368,
         0.6294,  0.6808,  0.6838,  0.6844,  0.7698,  0.7818,  0.8026,  0.7939,
         0.7805,  0.7977,  0.9042,  0.8685])}, 'mouth': {'faithfulness_correlation': -0.7060931899641578, 'region_drop': 0.12850773334503174, 'selectivity': 0.0009408888374848736, 'sensitivity_n': 0.0780404806137085, 'sufficiency': 0.045048683881759644, 'infidelity': 0.519499659538269, 'deletion_curve': tensor([0.8418, 0.8021, 0.8101, 0.7577, 0.7599, 0.7517, 0.7729, 0.7425, 0.7809,
        0.7375, 0.7218, 0.7349, 0.7119, 0.7207, 0.6911, 0.6463, 0.6393, 0.5652,
        0.5380, 0.5026]), 'insertion_curve': tensor([-0.1147, -0.0056, -0.0986, -0.1202, -0.1125,  0.0450,  0.0246,  0.0359,
         0.0778,  0.0806,  0.0434,  0.0548,  0.0376,  0.0490,  0.0410,  0.0411,
         0.0070, -0.0336, -0.0661, -0.0182])}, 'monkey_cap': {'faithfulness_correlation': 0.07857142857142857, 'region_drop': 0.11902546882629395, 'selectivity': 0.00030193761173179814, 'sensitivity_n': 0.12457650899887085, 'sufficiency': -0.2872251570224762, 'infidelity': 1.1921497583389282, 'deletion_curve': tensor([0.6855, 0.7556, 0.7658, 0.7606, 0.7485, 0.7612, 0.7531, 0.7592, 0.7355,
        0.7365, 0.7142, 0.7199, 0.7233, 0.7210, 0.7395, 0.7457, 0.7268, 0.7587,
        0.7540, 0.7395]), 'insertion_curve': tensor([-0.1919, -0.1888, -0.2524, -0.2411, -0.2373, -0.2872, -0.2589, -0.2465,
        -0.2680, -0.2860, -0.2629, -0.2603, -0.2333, -0.2118, -0.2271, -0.3258,
        -0.3091, -0.2767, -0.0060, -0.0294])}, 'eyes': {'faithfulness_correlation': -0.7569060773480665, 'region_drop': 0.03584647178649902, 'selectivity': 0.0008513492392226858, 'sensitivity_n': 0.024647951126098633, 'sufficiency': -0.20854955911636353, 'infidelity': 0.20547738671302795, 'deletion_curve': tensor([0.8555, 0.8555, 0.8503, 0.8628, 0.8628, 0.8443, 0.8386, 0.8386, 0.8386,
        0.8413, 0.8359, 0.8386, 0.8402, 0.8402, 0.8437, 0.8437, 0.8437, 0.8292,
        0.8292, 0.8292]), 'insertion_curve': tensor([-0.2519, -0.2519, -0.2449, -0.1996, -0.1996, -0.2085, -0.2083, -0.2083,
        -0.2083, -0.2311, -0.2171, -0.2258, -0.2329, -0.2329, -0.2614, -0.2614,
        -0.2614, -0.2722, -0.2722, -0.2722])}}, 'consolidated_scores': {'hair': 0.3333252474761434, 'scarf': 0.6666370423511578, 'glasses': 0.3333319047086307, 'cloth_mask': 0.6666622762357243, 'beard': 0.3333301918735941, 'face': 0.6666636612494051, 'mouth': 0.6666648231401754, 'monkey_cap': 0.6666611027565906, 'eyes': 0.33333126364856025}, 'causal_score': 0.666663646697998, 'spurious_score': 0.6666610836982727, 'causal_vs_spurious_gap': 2.562999725341797e-06},
        'reliability':{'per_region_metrics': {'hair': {'variance': tensor(0.0020), 'focus': tensor(0.0559), 'coverage': tensor(1.), 'rank_mean': tensor(0.9688)}, 'scarf': {'variance': tensor(0.0017), 'focus': tensor(0.0544), 'coverage': tensor(1.), 'rank_mean': tensor(0.9653)}, 'glasses': {'variance': tensor(0.0074), 'focus': tensor(0.1067), 'coverage': tensor(0.8117), 'rank_mean': tensor(0.9481)}, 'cloth_mask': {'variance': tensor(0.0137), 'focus': tensor(0.2959), 'coverage': tensor(1.), 'rank_mean': tensor(0.8578)}, 'beard': {'variance': tensor(0.0051), 'focus': tensor(0.1381), 'coverage': tensor(1.), 'rank_mean': tensor(0.9214)}, 'face': {'variance': tensor(0.0264), 'focus': tensor(0.7100), 'coverage': tensor(0.9684), 'rank_mean': tensor(0.6754)}, 'mouth': {'variance': tensor(0.0065), 'focus': tensor(0.1188), 'coverage': tensor(1.), 'rank_mean': tensor(0.9483)}, 'monkey_cap': {'variance': tensor(0.0150), 'focus': tensor(0.3210), 'coverage': tensor(0.9530), 'rank_mean': tensor(0.8423)}, 'eyes': {'variance': tensor(0.0013), 'focus': tensor(0.0258), 'coverage': tensor(0.6052), 'rank_mean': tensor(0.9556)}}, 'consolidated_scores': {'mean_causal_focus': tensor(0.7100), 'mean_spurious_focus': tensor(0.3210), 'causal_vs_spurious_gap': tensor(0.3891)}}
    }
'''
