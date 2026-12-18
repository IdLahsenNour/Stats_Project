# install.packages(c("glmnet", "dplyr", "ggplot2", "rstanarm"))

library(glmnet)
library(dplyr)
library(ggplot2)
library(mgcv)
library(rstanarm)

set.seed(42)
dir.create("figures", showWarnings = FALSE)

RUN_BAYES  <- TRUE            
drop_vars  <- character(0)  



# Loading and Setup
dat <- read.csv("data.csv")

non_pred <- c("CNT", "CNTSCHID", "CNTSTUID", "W_FSTUWT",
              paste0("PV", 1:10), "split", "y")
preds <- setdiff(names(dat), non_pred)

# drop columns that are entirely missing 
all_na <- preds[sapply(dat[preds], function(x) all(is.na(x)))]
if (length(all_na) > 0) cat("Dropping all-NA columns:", paste(all_na, collapse = ", "), "\n")
preds <- setdiff(preds, c(all_na, drop_vars))

bad <- preds[!sapply(dat[preds], is.numeric)]
if (length(bad) > 0) stop("Non-numeric predictors: ", paste(bad, collapse = ", "))

is_dummy <- sapply(dat[preds], function(x) all(x %in% c(0, 1)))
dummy_names <- preds[is_dummy]

cat("n =", nrow(dat), "| schools =", n_distinct(dat$CNTSCHID),
    "| d =", length(preds), "\n")

train <- filter(dat, split == "train")
test  <- filter(dat, split == "test")
X_train <- as.matrix(train[, preds]); y_train <- train$y
X_test  <- as.matrix(test[, preds]);  y_test  <- test$y

cat("train:", nrow(train), "students,", n_distinct(train$CNTSCHID), "schools\n")
cat("test: ", nrow(test),  "students,", n_distinct(test$CNTSCHID),  "schools\n")

# metrics 
# R2 is against the training mean so it is a strict out-of-sample R2
rmse <- function(y, yhat) sqrt(mean((y - yhat)^2))
r2   <- function(y, yhat) 1 - sum((y - yhat)^2) / sum((y - mean(y_train))^2)
add_result <- function(name, pred, n_params)
  data.frame(model = name, rmse = rmse(y_test, pred), r2 = r2(y_test, pred), n_params = n_params)



# EDA
print(summary(dat$y))
ggplot(dat, aes(y)) +
  geom_histogram(bins = 50, fill = "grey40", colour = "white") +
  labs(x = "Science score (PV1)", y = "Students") +
  theme_minimal()
ggsave("figures/outcome_hist.png", width = 6, height = 4, dpi = 300)



# OLS baseline
ols <- lm(y ~ ., data = train[, c("y", preds)])
ols_pred <- predict(ols, newdata = test)
cat("OLS train R2:", summary(ols)$r.squared, "\n")
if (any(is.na(coef(ols)))) warning("NA OLS coefficients (collinearity): ",
                                   paste(names(coef(ols))[is.na(coef(ols))], collapse = ", "))



# Ridge / Elastic Net / Lasso
# CV folds are assigned by school so students from one school never sit in both
# the fitting and validation folds.
K <- 10
sch <- unique(train$CNTSCHID)
fold_of_school <- setNames(sample(rep(1:K, length.out = length(sch))), sch)
foldid <- unname(fold_of_school[as.character(train$CNTSCHID)])

alphas <- c(ridge = 0, enet = 0.5, lasso = 1)
cv_fits <- lapply(alphas, function(a) cv.glmnet(X_train, y_train, alpha = a, foldid = foldid))

results <- list(add_result("OLS", ols_pred, sum(!is.na(coef(ols))) - 1))
for (nm in names(cv_fits)) {
  for (s in c("lambda.min", "lambda.1se")) {
    p  <- as.numeric(predict(cv_fits[[nm]], newx = X_test, s = s))
    nz <- sum(as.matrix(coef(cv_fits[[nm]], s = s))[-1, 1] != 0)
    results[[length(results) + 1]] <- add_result(paste(nm, s), p, nz)
  }
}

# Lasso figures
png("figures/lasso_cv.png", width = 1800, height = 1200, res = 300)
plot(cv_fits$lasso); dev.off()

png("figures/lasso_path.png", width = 1800, height = 1200, res = 300)
plot(cv_fits$lasso$glmnet.fit, xvar = "lambda", label = FALSE)
abline(v = log(cv_fits$lasso$lambda.1se), lty = 2)
dev.off()

# Variables kept by lasso at lambda.1se
cf <- as.matrix(coef(cv_fits$lasso, s = "lambda.1se"))
sel <- data.frame(variable = rownames(cf), coef = cf[, 1]) |>
  filter(variable != "(Intercept)", coef != 0) |>
  arrange(desc(abs(coef)))
print(sel)

sel$type <- ifelse(sel$variable %in% dummy_names,
                   "0/1 dummy (difference vs reference group)",
                   "Scale (points per 1 SD)")
sel$variable <- factor(sel$variable, levels = sel$variable[order(abs(sel$coef))])

ggplot(sel, aes(coef, variable)) +
  geom_col(fill = "grey40") +
  facet_grid(type ~ ., scales = "free_y", space = "free_y") +
  labs(x = "Lasso coefficient (lambda.1se)", y = NULL) +
  theme_minimal()
ggsave("figures/lasso_coefs.png", width = 7, height = 8, dpi = 300)
sel$variable <- as.character(sel$variable)



# Bayesian Regression
if (RUN_BAYES) {
  if (file.exists("bayes_fit.rds")) {
    bfit <- readRDS("bayes_fit.rds")
  } else {
    bfit <- stan_glm(y ~ ., data = train[, c("y", preds)], family = gaussian(),
                     prior = hs(), adapt_delta = 0.99,
                     chains = 4, iter = 1500, cores = 4, seed = 42)
    saveRDS(bfit, "bayes_fit.rds")
  }
  
  draws <- as.matrix(bfit)
  stopifnot(all(preds %in% colnames(draws)))
  draws <- draws[, preds, drop = FALSE]
  
  post <- data.frame(
    variable = preds,
    median = apply(draws, 2, median),
    lo = apply(draws, 2, quantile, 0.025),
    hi = apply(draws, 2, quantile, 0.975)
  )
  post$excludes_zero <- post$lo > 0 | post$hi < 0
  post$lasso_kept <- post$variable %in% sel$variable
  print(table(lasso_kept = post$lasso_kept, bayes_excludes_zero = post$excludes_zero))
  write.csv(post, "figures/bayes_coefs.csv", row.names = FALSE)
  
  ggplot(post, aes(median, reorder(variable, abs(median)), colour = lasso_kept)) +
    geom_pointrange(aes(xmin = lo, xmax = hi), size = 0.3) +
    geom_vline(xintercept = 0, linetype = 2) +
    labs(x = "Posterior median and 95% interval", y = NULL, colour = "Kept by lasso") +
    theme_minimal()
  ggsave("figures/bayes_coefs.png", width = 7, height = 8, dpi = 300)
  
  # posterior predictive check
  pp_check(bfit, plotfun = "dens_overlay", nreps = 30) + theme_minimal()
  ggsave("figures/bayes_ppc.png", width = 6, height = 4, dpi = 300)
  
  # test predictions from posterior medians
  alpha <- coef(bfit)[["(Intercept)"]]
  bayes_pred <- as.numeric(alpha + X_test %*% post$median)
  results[[length(results) + 1]] <- add_result("Bayes horseshoe", bayes_pred, sum(post$excludes_zero))
}



# GAM
# Smooth terms for the key continuous predictors, linear terms for the rest.
smooth_vars <- intersect(c("escs", "science_efficacy", "JOYSCIE", "STBELSCIE", "ENVAWARE", "CURIO"), preds)
linear_vars <- setdiff(preds, smooth_vars)
gam_formula <- as.formula(paste("y ~",
                                paste(c(sprintf("s(%s, k = 6)", smooth_vars), linear_vars), collapse = " + ")))

gam_fit <- bam(gam_formula, data = train, method = "fREML", discrete = TRUE)
# edf near 1 = effectively linear
# edf > 2 = clearly non-linear
print(summary(gam_fit))     
cat("AIC OLS:", AIC(ols), "| AIC GAM:", AIC(gam_fit), "\n")

png("figures/gam_smooths.png", width = 2400, height = 1600, res = 300)
plot(gam_fit, pages = 1, shade = TRUE, scale = 0)
dev.off()

gam_pred <- as.numeric(predict(gam_fit, newdata = test))
results[[length(results) + 1]] <- add_result("GAM", gam_pred, round(sum(gam_fit$edf)) - 1)



# Final Comparaison Table
results <- do.call(rbind, results)
results[, c("rmse", "r2")] <- round(results[, c("rmse", "r2")], 3)
print(results)
write.csv(results, "figures/part1_results.csv", row.names = FALSE)