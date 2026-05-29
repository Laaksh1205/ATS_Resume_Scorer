from backend.services.benchmarks import get_role_benchmark

def test_get_role_benchmark_exact_match():
    assert get_role_benchmark("Software Engineer") == 72.0
    assert get_role_benchmark("data scientist") == 75.0

def test_get_role_benchmark_seniority_modifier():
    # Seniority takes precedence
    assert get_role_benchmark("Senior Software Engineer") == 78.0
    assert get_role_benchmark("Junior Developer") == 60.0
    assert get_role_benchmark("Lead Data Scientist") == 80.0

def test_get_role_benchmark_partial_match():
    assert get_role_benchmark("Backend Developer") == 70.0
    assert get_role_benchmark("HR Associate") == 64.0

def test_get_role_benchmark_unrecognized_returns_default():
    assert get_role_benchmark("Professional Astronaut") == 65.0
    assert get_role_benchmark("") == 65.0
    assert get_role_benchmark(None) == 65.0
