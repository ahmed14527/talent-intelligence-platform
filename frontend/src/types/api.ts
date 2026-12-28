export interface TokenPairResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
  user_id: string;
  organization_id: string;
  organization_name: string;
  role: string;
}

export interface CurrentUser {
  user_id: string;
  email: string;
  full_name: string;
  organization_id: string;
  organization_name: string;
  role: string;
  permissions: string[];
  is_platform_admin?: boolean;
  platform_permissions?: string[];
}

export interface Paginated<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface CandidateSkill {
  id: string;
  raw_name: string;
  normalized_name: string;
  taxonomy_id: string | null;
  proficiency: string;
  years_experience: number;
}

export interface Candidate {
  id: string;
  organization_id: string;
  full_name: string;
  email: string | null;
  phone: string | null;
  location: string | null;
  headline: string | null;
  current_role: string | null;
  years_experience: number;
  summary: string;
  certifications_json: string[];
  resume_filename: string | null;
  parsed_metadata_json: Record<string, unknown>;
  data_origin: string;
  version: number;
  is_anonymized: boolean;
  skills: CandidateSkill[];
  experiences: Array<{
    id: string;
    title: string;
    company: string;
    duration_months: number;
    description: string;
  }>;
  education: Array<{
    id: string;
    institution: string;
    degree: string;
    field_of_study: string;
    graduation_year: number | null;
  }>;
  created_at: string;
  updated_at: string;
}

export interface JobRequirement {
  id: string;
  raw_skill: string;
  normalized_skill: string;
  taxonomy_id: string | null;
  requirement_type: 'required' | 'preferred';
  weight: number;
  min_years: number;
}

export interface Job {
  id: string;
  organization_id: string;
  title: string;
  department: string | null;
  location: string | null;
  employment_type: string;
  seniority_level: string;
  min_experience_years: number;
  max_experience_years: number | null;
  education_requirement: string;
  description: string;
  responsibilities: string;
  status: string;
  data_origin: string;
  version: number;
  requirements: JobRequirement[];
  created_at: string;
  updated_at: string;
}

export interface MatchExplanation {
  summary: string;
  matched_required_skills: string[];
  missing_required_skills: string[];
  matched_preferred_skills: string[];
  transferable_skills: Array<{
    missing_skill: string;
    transferable_from: string;
    taxonomy_weight: number;
  }>;
  experience_delta_years: number;
  raw_cosine_similarity: number;
  calibrated_confidence: number;
  score_disclosure: string;
}

export interface MatchResult {
  id: string;
  matching_request_id: string;
  candidate_id: string;
  job_id: string;
  model_version: string;
  similarity_score: number;
  calibrated_confidence: number;
  calibration_target: string;
  explanation: MatchExplanation;
  latency_ms: number;
  created_at: string;
}

export interface RankedCandidate {
  rank_position: number;
  candidate_id: string;
  candidate_name: string;
  current_role: string | null;
  ranking_score: number;
  similarity_score: number;
  calibrated_confidence: number;
  feature_contributions: Record<string, number>;
  explanation: MatchExplanation;
}

export interface RankingResponse {
  job_id: string;
  job_title: string;
  model_version: string;
  matching_model_version: string;
  ranking_mode: string;
  latency_ms: number;
  candidates_scored: number;
  candidates_eligible: number;
  ranked_candidates: RankedCandidate[];
}

export interface SkillGapItem {
  skill: string;
  taxonomy_id: string | null;
  requirement_type: string;
  gap_probability?: number;
  importance_score: number;
  predicted_transfer_readiness?: number;
  transferable_sources?: Array<{
    candidate_skill: string;
    taxonomy_transfer_weight: number;
  }>;
}

export interface SkillGapResponse {
  recommendation_id: string;
  candidate_id: string;
  job_id: string;
  model_version: string;
  required_skill_coverage: number;
  matched_skills: SkillGapItem[];
  missing_required_skills: SkillGapItem[];
  missing_preferred_skills: SkillGapItem[];
  taxonomy_source: string;
  latency_ms: number;
}

export interface CareerPathResponse {
  recommendation_id: string;
  candidate_id: string;
  current_role_category: string;
  model_version: string;
  recommendations: Array<{
    role_category: string;
    role_title: string;
    onet_code: string;
    recommendation_score: number;
    is_hiring_probability: boolean;
    current_skill_alignment: number;
    required_skill_transitions: string[];
    matched_core_skills: string[];
  }>;
  disclaimer: string;
  latency_ms: number;
}

export interface RegisteredModel {
  model_name: string;
  version: string;
  stage: string;
  artifact_checksum_sha256: string;
  dataset_version: string;
  data_origin: string;
  git_revision: string;
  seed: number;
  metrics: Record<string, unknown>;
  mlflow_run_id: string | null;
  registered_at: string;
  training_history?: Array<Record<string, number>>;
}

export interface DashboardOverview {
  organization_name: string;
  candidates_count: number;
  jobs_count: number;
  open_jobs_count: number;
  matching_runs_count: number;
  avg_calibrated_confidence: number | null;
  active_models_count: number;
  recent_matches: Array<{
    id: string;
    candidate_id: string;
    job_id: string;
    model_version: string;
    similarity_score: number;
    calibrated_confidence: number;
    latency_ms: number;
    created_at: string;
  }>;
  data_origins_present: string[];
}
