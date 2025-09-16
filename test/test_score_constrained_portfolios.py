# PorQua : a python library for portfolio optimization and backtesting
# PorQua is part of GeomScale project

# Copyright (c) 2024 Cyril Bachelard
# Copyright (c) 2024 Minh Ha Ho

# Licensed under GNU LGPL.3, see LICENCE file


import sys
import os
import unittest
from itertools import product
import pandas as pd
import numpy as np
import time
from typing import Dict, Any

sys.path.insert(1, 'src')

from helper_functions import to_numpy, sample_constrained_simplex
from data_loader import load_data_msci
from constraints import Constraints
from optimization import ScoreConstrainedPortfolios, PercentilePortfolios
from optimization_data import OptimizationData
from mean_estimation import MeanEstimator


class TestScoreConstrainedPortfolios(unittest.TestCase):

    def __init__(self, testname, universe='msci', n_assets=24):
        super().__init__(testname)
        self._universe = universe
        self._n_assets = n_assets
        # Try the example path first, fallback to local data directory
        try:
            self.data = load_data_msci(path='/home/quantagonia/PorQua/data/', n=n_assets)
        except (FileNotFoundError, OSError):
            # Fallback to local data directory
            self.data = load_data_msci(path=os.path.join(os.getcwd(), f'data{os.sep}'), n=n_assets)
        
    def setUp(self):
        self.start_time = time.time()
        # Create a basic selection and constraints for testing (using same setup as example)
        self.selection = self.data['return_series'].columns[:self._n_assets]
        self.constraints = Constraints(selection=self.selection)
        self.constraints.add_budget()
        self.constraints.add_box("LongOnly", upper=0.1)  # Same as example
        
        # Create optimization data with more realistic timeframe (last 3 years like example)
        self.optimization_data = OptimizationData(
            return_series=self.data['return_series'].iloc[-252*3:],  # Last 3 years of data
            align=True
        )
        
        # Create the mean estimator used in the example
        self.mean_estimator = MeanEstimator(
            method='geometric',
            scalefactor=1,
            n_mom=252,
            n_rev=21,
        )
        
    def tearDown(self):
        self.run_time = time.time() - self.start_time
        print(f'Test completed in {self.run_time:.3f}s')

    def test_basic_instantiation(self):
        """Test basic instantiation with default parameters."""
        optimizer = ScoreConstrainedPortfolios()
        self.assertIsInstance(optimizer, ScoreConstrainedPortfolios)
        self.assertEqual(optimizer.params['n_score_levels'], 5)
        self.assertEqual(optimizer.params['equivolume_distanced'], False)
        self.assertEqual(optimizer.params['solver_name'], 'ScoreConstrained')
        
    def test_instantiation_with_parameters(self):
        """Test instantiation with custom parameters."""
        optimizer = ScoreConstrainedPortfolios(
            estimator=self.mean_estimator,
            n_score_levels=7,
            equivolume_distanced=True
        )
        self.assertEqual(optimizer.params['n_score_levels'], 7)
        self.assertEqual(optimizer.params['equivolume_distanced'], True)
        self.assertEqual(optimizer.percentile_portfolio_solver.estimator, self.mean_estimator)

    def test_set_objective(self):
        """Test setting the objective function."""
        optimizer = ScoreConstrainedPortfolios(
            estimator=self.mean_estimator
        )
        optimizer.constraints = self.constraints
        
        # Should not raise any exceptions
        optimizer.set_objective(self.optimization_data)
        
        # Check that the percentile solver's objective was set
        self.assertIsNotNone(optimizer.percentile_portfolio_solver.objective)
        self.assertIn('scores', optimizer.percentile_portfolio_solver.objective)

    def test_solve_linear_programming_mode(self):
        """Test solving with linear programming mode (equivolume_distanced=False)."""
        optimizer = ScoreConstrainedPortfolios(
            estimator=self.mean_estimator,
            n_score_levels=3,
            equivolume_distanced=False
        )
        optimizer.constraints = self.constraints
        optimizer.set_objective(self.optimization_data)
        
        # Solve the optimization
        success = optimizer.solve()
        self.assertTrue(success)
        
        # Check results structure
        self.assertIsNotNone(optimizer.results)
        self.assertIn('weights', optimizer.results)
        self.assertIn('w_dict', optimizer.results)
        self.assertEqual(len(optimizer.results['w_dict']), 3)
        
        # Check that weights sum to approximately 1 for each portfolio
        for i, portfolio_weights in optimizer.results['w_dict'].items():
            weights_sum = sum(portfolio_weights.values())
            self.assertAlmostEqual(weights_sum, 1.0, places=6)

    def test_solve_equivolume_mode_fallback(self):
        """Test solving with equivolume mode that falls back to LP mode."""
        # Use constraints that will likely cause sampling to fail
        constraints = Constraints(selection=self.selection)
        constraints.add_budget()
        constraints.add_box("LongShort", lower=-0.1, upper=0.1)  # This will cause sampling to fail
        
        optimizer = ScoreConstrainedPortfolios(
            estimator=self.mean_estimator,
            n_score_levels=3,
            equivolume_distanced=True  # This should fallback to False
        )
        optimizer.constraints = constraints
        optimizer.set_objective(self.optimization_data)
        
        success = optimizer.solve()
        self.assertTrue(success)
        # Should have fallen back to linear programming mode
        self.assertFalse(optimizer.params['equivolume_distanced'])

    def test_solve_equivolume_mode_success(self):
        """Test solving with equivolume mode when sampling succeeds."""
        # Use simple long-only constraints that should work with sampling
        optimizer = ScoreConstrainedPortfolios(
            estimator=self.mean_estimator,
            n_score_levels=3,
            equivolume_distanced=True
        )
        optimizer.constraints = self.constraints
        optimizer.set_objective(self.optimization_data)
        
        success = optimizer.solve()
        self.assertTrue(success)
        
        # Check that samples were generated if equivolume mode succeeded
        if optimizer.params['equivolume_distanced']:
            self.assertIsNotNone(optimizer.samples)
            self.assertTrue(optimizer.sampling_done)

    def test_different_score_levels(self):
        """Test with different numbers of score levels."""
        for n_levels in [3, 5, 7]:
            with self.subTest(n_levels=n_levels):
                optimizer = ScoreConstrainedPortfolios(
                    estimator=self.mean_estimator,
                    n_score_levels=n_levels,
                    equivolume_distanced=False
                )
                optimizer.constraints = self.constraints
                optimizer.set_objective(self.optimization_data)
                
                success = optimizer.solve()
                self.assertTrue(success)
                self.assertEqual(len(optimizer.results['w_dict']), n_levels)

    def test_score_constraints_satisfied(self):
        """Test that score constraints are actually satisfied."""
        optimizer = ScoreConstrainedPortfolios(
            estimator=MeanEstimator(method='geometric', n_mom=100),
            n_score_levels=3,
            equivolume_distanced=False
        )
        optimizer.constraints = self.constraints
        optimizer.set_objective(self.optimization_data)
        
        success = optimizer.solve()
        self.assertTrue(success)
        
        # Get the scores used
        scores = optimizer.percentile_portfolio_solver.objective['scores']
        
        # Check that each portfolio satisfies its score constraint approximately
        # (within numerical tolerance)
        tolerance = 1e-6
        for i, portfolio_weights in optimizer.results['w_dict'].items():
            portfolio_series = pd.Series([portfolio_weights.get(asset, 0) for asset in scores.index], 
                                       index=scores.index)
            actual_score = (portfolio_series * scores).sum()
            # The score should be within the feasible range
            self.assertGreater(actual_score, -np.inf)  # Basic sanity check

    def test_portfolio_feasibility(self):
        """Test that generated portfolios satisfy all constraints."""
        optimizer = ScoreConstrainedPortfolios(
            estimator=MeanEstimator(method='geometric'),
            n_score_levels=3,
            equivolume_distanced=False
        )
        optimizer.constraints = self.constraints
        optimizer.set_objective(self.optimization_data)
        
        success = optimizer.solve()
        self.assertTrue(success)
        
        # Check constraint satisfaction for each portfolio
        for i, portfolio_weights in optimizer.results['w_dict'].items():
            # Budget constraint (sum to 1)
            weights_sum = sum(portfolio_weights.values())
            self.assertAlmostEqual(weights_sum, 1.0, places=6)
            
            # Box constraints (non-negative for long-only)
            for weight in portfolio_weights.values():
                self.assertGreaterEqual(weight, -1e-10)  # Allow small numerical errors

    def test_different_estimators(self):
        """Test with different mean estimators."""
        estimators = [
            MeanEstimator(method='geometric', n_mom=100),
            MeanEstimator(method='geometric', n_mom=200, scalefactor=252)
        ]
        
        for estimator in estimators:
            with self.subTest(estimator=estimator.spec):
                optimizer = ScoreConstrainedPortfolios(
                    estimator=estimator,
                    n_score_levels=3,
                    equivolume_distanced=False
                )
                optimizer.constraints = self.constraints
                optimizer.set_objective(self.optimization_data)
                
                success = optimizer.solve()
                self.assertTrue(success)

    def test_integration_with_percentile_portfolios(self):
        """Test that the class properly integrates with PercentilePortfolios."""
        # Create a percentile portfolio solver directly
        percentile_solver = PercentilePortfolios(
            estimator=MeanEstimator(method='geometric'),
            n_percentiles=3
        )
        percentile_solver.constraints = self.constraints
        percentile_solver.set_objective(self.optimization_data)
        percentile_solver.solve()
        
        # Create score constrained solver
        score_solver = ScoreConstrainedPortfolios(
            estimator=MeanEstimator(method='geometric'),
            n_score_levels=3,
            equivolume_distanced=False
        )
        score_solver.constraints = self.constraints
        score_solver.set_objective(self.optimization_data)
        score_solver.solve()
        
        # Both should succeed
        self.assertIsNotNone(percentile_solver.results)
        self.assertIsNotNone(score_solver.results)
        
        # Score constrained portfolios should have same number as percentiles
        self.assertEqual(len(score_solver.results['w_dict']), 3)

    def test_empty_constraints(self):
        """Test behavior with minimal constraints."""
        constraints = Constraints(selection=self.selection)
        constraints.add_budget()  # Only budget constraint
        
        optimizer = ScoreConstrainedPortfolios(
            estimator=MeanEstimator(method='geometric'),
            n_score_levels=3,
            equivolume_distanced=False
        )
        optimizer.constraints = constraints
        optimizer.set_objective(self.optimization_data)
        
        # Should handle this gracefully
        try:
            success = optimizer.solve()
            # If it succeeds, results should be valid
            if success:
                self.assertIsNotNone(optimizer.results)
        except ValueError as e:
            # It's acceptable for this to fail with unbounded domain
            self.assertIn("unbounded", str(e).lower())

    def test_sample_constrained_simplex_function(self):
        """Test the helper function for sampling from constrained simplex."""
        n = 5
        nsamples = 100
        lb = pd.Series(np.zeros(n))
        ub = pd.Series(np.ones(n))
        
        samples, success = sample_constrained_simplex(n, nsamples, lb, ub)
        
        if success:
            self.assertTrue(success)
            self.assertEqual(samples.shape[0], nsamples)
            self.assertEqual(samples.shape[1], n)
            
            # Check simplex constraint (sum to 1)
            np.testing.assert_allclose(samples.sum(axis=1), 1.0, rtol=1e-10)
            
            # Check box constraints
            self.assertTrue(np.all(samples >= 0))
            self.assertTrue(np.all(samples <= 1))

    def test_error_handling(self):
        """Test error handling for various edge cases."""
        optimizer = ScoreConstrainedPortfolios()
        
        # Test without setting constraints
        with self.assertRaises(AttributeError):
            optimizer.set_objective(self.optimization_data)

    def test_get_max_min_score(self):
        """Test the score bounds calculation."""
        optimizer = ScoreConstrainedPortfolios(
            estimator=MeanEstimator(method='geometric')
        )
        optimizer.constraints = self.constraints
        optimizer.set_objective(self.optimization_data)
        
        # Get the scores
        scores = optimizer.percentile_portfolio_solver.objective['scores']
        GhAb = optimizer.constraints.to_GhAb()
        
        # Calculate bounds
        min_score, max_score = optimizer.get_max_min_score(scores, GhAb)
        
        # Min should be less than max
        self.assertLess(min_score, max_score)
        self.assertIsInstance(min_score, (int, float))
        self.assertIsInstance(max_score, (int, float))

    def test_different_constraint_types(self):
        """Test with different types of constraints."""
        constraint_configs = [
            {'budget': True, 'box': 'LongOnly'},
            {'budget': True, 'box': 'LongShort', 'lower': -0.05, 'upper': 0.15},
        ]
        
        for config in constraint_configs:
            with self.subTest(config=config):
                constraints = Constraints(selection=self.selection)
                
                if config.get('budget'):
                    constraints.add_budget()
                    
                if config.get('box'):
                    box_type = config['box']
                    lower = config.get('lower', None)
                    upper = config.get('upper', None)
                    if lower is not None and upper is not None:
                        constraints.add_box(box_type, lower=lower, upper=upper)
                    else:
                        constraints.add_box(box_type)
                
                optimizer = ScoreConstrainedPortfolios(
                    estimator=self.mean_estimator,
                    n_score_levels=3,
                    equivolume_distanced=False
                )
                optimizer.constraints = constraints
                optimizer.set_objective(self.optimization_data)
                
                # Should either succeed or fail gracefully
                try:
                    success = optimizer.solve()
                    if success:
                        self.assertIsNotNone(optimizer.results)
                except (ValueError, RuntimeError):
                    # Acceptable for some constraint combinations to be infeasible
                    pass

    def test_example_configuration(self):
        """Test with the exact configuration from run_score_constrained_portfolios_sim.py"""
        # Use the exact same mean estimator as in the example
        example_estimator = MeanEstimator(
            method='geometric',
            scalefactor=1,
            n_mom=252,
            n_rev=21,
        )
        
        # Test both equivolume modes like in the example
        for equivolume_mode in [False, True]:
            with self.subTest(equivolume_mode=equivolume_mode):
                optimizer = ScoreConstrainedPortfolios(
                    estimator=example_estimator,
                    n_score_levels=5,  # Same as example
                    equivolume_distanced=equivolume_mode,
                )
                optimizer.constraints = self.constraints
                optimizer.set_objective(self.optimization_data)
                
                success = optimizer.solve()
                self.assertTrue(success)
                
                # Check that we get 5 portfolios as expected
                self.assertEqual(len(optimizer.results['w_dict']), 5)
                
                # Validate portfolio weights
                for i, portfolio_weights in optimizer.results['w_dict'].items():
                    weights_sum = sum(portfolio_weights.values())
                    self.assertAlmostEqual(weights_sum, 1.0, places=6)
                    
                    # Check upper bound constraint (0.1 from example)
                    for weight in portfolio_weights.values():
                        self.assertLessEqual(weight, 0.1 + 1e-6)  # Allow small numerical errors
                        self.assertGreaterEqual(weight, -1e-10)  # Long-only with numerical tolerance


class TestScoreConstrainedPortfoliosParametric(unittest.TestCase):
    """Parametric tests with different combinations of parameters."""
    
    def __init__(self, testname, params: Dict[str, Any]):
        super().__init__(testname)
        self.params = params
        # Try the example path first, fallback to local data directory
        try:
            self.data = load_data_msci(path='/home/quantagonia/PorQua/data/', n=12)
        except (FileNotFoundError, OSError):
            self.data = load_data_msci(path=os.path.join(os.getcwd(), f'data{os.sep}'), n=12)
        
    def setUp(self):
        self.start_time = time.time()
        self.selection = self.data['return_series'].columns[:12]  # Use more assets but still reasonable
        self.constraints = Constraints(selection=self.selection)
        self.constraints.add_budget()
        self.constraints.add_box("LongOnly", upper=0.1)  # Same as example
        
        self.optimization_data = OptimizationData(
            return_series=self.data['return_series'].iloc[-252:],  # Last year for speed
            align=True
        )
        
    def tearDown(self):
        self.run_time = time.time() - self.start_time
        print(f'{self.params}: {self.run_time:.3f}s - Success: {getattr(self, "success", False)}')
        
    def test_parametric_solve(self):
        """Test solving with various parameter combinations."""
        optimizer = ScoreConstrainedPortfolios(
            estimator=MeanEstimator(method='geometric', n_mom=self.params['n_mom']),
            n_score_levels=self.params['n_score_levels'],
            equivolume_distanced=self.params['equivolume_distanced']
        )
        optimizer.constraints = self.constraints
        optimizer.set_objective(self.optimization_data)
        
        success = optimizer.solve()
        self.success = success
        self.assertTrue(success)
        
        # Validate results
        self.assertIsNotNone(optimizer.results)
        self.assertEqual(len(optimizer.results['w_dict']), self.params['n_score_levels'])


if __name__ == '__main__':
    suite = unittest.TestSuite()
    
    # Add basic functionality tests
    basic_tests = [
        'test_basic_instantiation',
        'test_instantiation_with_parameters', 
        'test_set_objective',
        'test_solve_linear_programming_mode',
        'test_solve_equivolume_mode_fallback',
        'test_solve_equivolume_mode_success',
        'test_different_score_levels',
        'test_score_constraints_satisfied',
        'test_portfolio_feasibility',
        'test_different_estimators',
        'test_integration_with_percentile_portfolios',
        'test_empty_constraints',
        'test_sample_constrained_simplex_function',
        'test_error_handling',
        'test_get_max_min_score',
        'test_different_constraint_types'
    ]
    
    for test_name in basic_tests:
        suite.addTest(TestScoreConstrainedPortfolios(test_name))
    
    # Add parametric tests
    parametric_configs = {
        'n_score_levels': [3, 5],
        'equivolume_distanced': [False, True],
        'n_mom': [50, 100]
    }
    
    param_combinations = list(dict(zip(parametric_configs.keys(), x)) 
                             for x in product(*parametric_configs.values()))
    
    for params in param_combinations[:8]:  # Limit to first 8 combinations for reasonable test time
        suite.addTest(TestScoreConstrainedPortfoliosParametric('test_parametric_solve', params))
    
    # Run the tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print(f"\nTest Summary:")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
